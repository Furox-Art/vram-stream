"""CPU offload for training with PyTorch FSDP2 and Hugging Face Trainer."""

import importlib
from contextlib import nullcontext

from .engine import DeviceUnavailableError
from .planner import _integer


def _pytorch():
    try:
        return importlib.import_module("torch")
    except (ImportError, OSError, RuntimeError) as error:
        raise DeviceUnavailableError("install a working build of PyTorch") from error


def _require_bool(value, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be a bool")
    return value


def offload_activations(*, pin_memory: bool = True):
    """Save tensors needed by backward in CPU memory during the forward pass."""
    _require_bool(pin_memory, "pin_memory")
    return _pytorch().autograd.graph.save_on_cpu(pin_memory=pin_memory)


def _resident_groups_within_budget(layers, budget_bytes):
    groups = []
    covered_modules = set()
    for layer in layers:
        parameters = {}
        for module in layer.modules():
            if id(module) in covered_modules:
                continue
            covered_modules.add(id(module))
            for parameter in module.parameters(recurse=False):
                parameters[id(parameter)] = parameter
        # AdamW adds two state tensors to the parameter and its gradient.
        state_bytes = sum(
            (4 if parameter.requires_grad else 1)
            * parameter.numel()
            * parameter.element_size()
            for parameter in parameters.values()
        )
        if state_bytes:
            groups.append((state_bytes, id(layer)))

    resident = set()
    for state_bytes, layer_id in sorted(groups, key=lambda group: group[0], reverse=True):
        if state_bytes <= budget_bytes:
            resident.add(layer_id)
            budget_bytes -= state_bytes
    return resident


def offload_model(
    model,
    *,
    layers=(),
    keep_forward_layers=(),
    resident_layers=(),
    resident_state_budget_bytes: int | None = None,
    mesh=None,
    pin_memory: bool = True,
):
    """Apply FSDP2 CPU offload to a model and its selected layer groups in place.

    Groups in ``resident_layers`` keep their parameter shards, gradients and
    optimizer state on the training device. The other groups use CPU offload.
    Select groups from ``layers`` that fit alongside the model's working memory.

    A ``resident_state_budget_bytes`` budget selects those groups automatically.
    It estimates AdamW tensor storage using four copies of each trainable
    parameter and one copy of each frozen parameter before sharding. Groups
    are considered by decreasing estimated size. Allow separate VRAM for
    activations, gathered parameters, and other temporary allocations.

    Choose a subset of ``layers`` with ``keep_forward_layers`` to keep their
    gathered parameters in VRAM between forward and backward. This avoids
    gathering them again during backward and uses more VRAM when they are held.

    Initialize torch.distributed before calling this function. Create the
    optimizer from the wrapped model's parameters after this call.
    """
    _require_bool(pin_memory, "pin_memory")
    torch = _pytorch()
    try:
        fsdp = importlib.import_module("torch.distributed.fsdp")
        offload_policy = fsdp.CPUOffloadPolicy(pin_memory=pin_memory)
        fully_shard = fsdp.fully_shard
    except (ImportError, AttributeError, OSError, RuntimeError) as error:
        raise DeviceUnavailableError(
            "install PyTorch with FSDP2 CPUOffloadPolicy"
        ) from error
    if not torch.distributed.is_initialized():
        raise RuntimeError("initialize torch.distributed before applying FSDP2 offload")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a PyTorch module")

    children = list(model.modules())
    positions = {id(layer): index for index, layer in enumerate(children)}
    selected = list(layers)
    identities = {id(layer) for layer in selected}
    if (
        len(identities) != len(selected)
        or id(model) in identities
        or not identities <= positions.keys()
    ):
        raise ValueError("layers must contain distinct submodules of model")
    kept = {id(layer) for layer in keep_forward_layers}
    if not kept <= identities:
        raise ValueError("keep_forward_layers must be a subset of layers")
    resident = {id(layer) for layer in resident_layers}
    if not resident <= identities:
        raise ValueError("resident_layers must be a subset of layers")

    # FSDP2 wraps child groups before their parents.
    ordered = sorted(selected, key=lambda value: positions[id(value)], reverse=True)
    if resident_state_budget_bytes is not None:
        budget = _integer(resident_state_budget_bytes, "resident_state_budget_bytes", 0)
        if resident:
            raise ValueError("choose resident_layers or resident_state_budget_bytes")
        if budget:
            resident = _resident_groups_within_budget(ordered, budget)

    for layer in ordered:
        options = {"mesh": mesh, "reshard_after_forward": id(layer) not in kept}
        if id(layer) not in resident:
            options["offload_policy"] = offload_policy
        fully_shard(layer, **options)
    return fully_shard(
        model, mesh=mesh, offload_policy=offload_policy, reshard_after_forward=True
    )


def zero3_cpu_offload_config(
    *, pin_memory: bool = True, bucket_elements: int = 2**23,
    param_persistence_threshold: int | None = None,
) -> dict:
    """Create a DeepSpeed ZeRO-3 CPU-offload configuration for TrainingArguments.

    ``param_persistence_threshold`` (in elements) keeps parameters at or
    below that size resident on the GPU between steps instead of
    re-transferring them every step; ``None`` leaves DeepSpeed's default.
    Larger values trade VRAM for fewer CPU<->GPU transfers of small
    parameters, which is usually the latency-bound part of offloaded
    training.
    """
    _require_bool(pin_memory, "pin_memory")
    bucket_elements = _integer(bucket_elements, "bucket_elements", 1)
    zero_optimization = {
        "stage": 3,
        "offload_param": {"device": "cpu", "pin_memory": pin_memory},
        "offload_optimizer": {"device": "cpu", "pin_memory": pin_memory},
        "overlap_comm": True,
        "contiguous_gradients": True,
        "reduce_bucket_size": bucket_elements,
        "stage3_prefetch_bucket_size": bucket_elements,
        "stage3_gather_16bit_weights_on_model_save": True,
    }
    if param_persistence_threshold is not None:
        zero_optimization["stage3_param_persistence_threshold"] = _integer(
            param_persistence_threshold, "param_persistence_threshold", 0
        )
    return {
        "bf16": {"enabled": "auto"},
        "fp16": {"enabled": "auto"},
        "zero_optimization": zero_optimization,
        "zero_allow_untested_optimizer": True,
        "zero_force_ds_cpu_optimizer": False,
        "gradient_clipping": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "train_batch_size": "auto",
        "gradient_accumulation_steps": "auto",
    }


def create_offload_trainer(*args, pin_activations: bool = True, **kwargs):
    """Create a Hugging Face Trainer that offloads saved forward tensors.

    When the training arguments carry no DeepSpeed configuration, the
    ZeRO-3 CPU-offload profile is injected so offloading is the default
    path rather than an opt-in; an explicit profile is left untouched.
    Dataloader pinning/persistence defaults are filled in the same way.
    """
    _require_bool(pin_activations, "pin_activations")
    torch = _pytorch()
    try:
        from transformers import Trainer
    except (ImportError, OSError, RuntimeError) as error:
        raise DeviceUnavailableError(
            "install Transformers and Accelerate to use Trainer"
        ) from error

    trainer_args = kwargs.get("args")
    if trainer_args is None and len(args) >= 2:
        trainer_args = args[1]
    if trainer_args is not None and hasattr(trainer_args, "deepspeed"):
        # Seamless offload: a caller that did not configure DeepSpeed gets
        # the ZeRO-3 CPU-offload profile instead of silently training
        # without offload; an explicit profile is never overridden.
        if getattr(trainer_args, "deepspeed") is None:
            trainer_args.deepspeed = zero3_cpu_offload_config()
        if getattr(trainer_args, "dataloader_pin_memory", None) is None:
            trainer_args.dataloader_pin_memory = True
        if (
            getattr(trainer_args, "dataloader_num_workers", 0)
            and getattr(trainer_args, "dataloader_persistent_workers", None) is None
        ):
            trainer_args.dataloader_persistent_workers = True

    class ActivationOffloadTrainer(Trainer):
        def compute_loss(self, model, inputs, *loss_args, **loss_kwargs):
            context = (
                offload_activations(pin_memory=pin_activations)
                if model.training and torch.is_grad_enabled()
                else nullcontext()
            )
            with context:
                return super().compute_loss(model, inputs, *loss_args, **loss_kwargs)

    return ActivationOffloadTrainer(*args, **kwargs)
