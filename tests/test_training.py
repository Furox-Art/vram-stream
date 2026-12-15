import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from vram_stream import (
    DeviceUnavailableError,
    create_offload_trainer,
    offload_model,
    training,
    zero3_cpu_offload_config,
)
from vram_stream.dataloader import _map_tensors


def test_zero3_profile_offloads_model_and_optimizer():
    config = zero3_cpu_offload_config(pin_memory=False, bucket_elements=4096)
    zero = config["zero_optimization"]
    assert zero["stage"] == 3
    assert (
        zero["offload_param"]
        == zero["offload_optimizer"]
        == {"device": "cpu", "pin_memory": False}
    )
    assert zero["stage3_prefetch_bucket_size"] == 4096
    assert "stage3_param_persistence_threshold" not in zero
    assert config["gradient_accumulation_steps"] == "auto"
    with pytest.raises(ValueError, match="bucket_elements"):
        zero3_cpu_offload_config(bucket_elements=0)
    persistent = zero3_cpu_offload_config(param_persistence_threshold=0)
    assert persistent["zero_optimization"]["stage3_param_persistence_threshold"] == 0
    with pytest.raises(ValueError, match="param_persistence_threshold"):
        zero3_cpu_offload_config(param_persistence_threshold=-1)


def test_fsdp_wraps_children_before_root(monkeypatch):
    class Module:
        def __init__(self, *children, parameters=()):
            self.children = children
            self.own_parameters = parameters

        def modules(self):
            yield self
            for child in self.children:
                yield from child.modules()

        def parameters(self, *, recurse):
            assert not recurse
            return iter(self.own_parameters)

    trainable = SimpleNamespace(
        numel=lambda: 5, element_size=lambda: 4, requires_grad=True
    )
    frozen = SimpleNamespace(numel=lambda: 6, element_size=lambda: 4, requires_grad=False)
    child = Module(parameters=(trainable,))
    group = Module(child, parameters=(frozen,))
    model = Module(group)
    calls = []

    def shard(module, **kwargs):
        calls.append((module, kwargs))
        return module

    torch = SimpleNamespace(
        nn=SimpleNamespace(Module=Module),
        distributed=SimpleNamespace(is_initialized=lambda: True),
    )
    fsdp = SimpleNamespace(
        CPUOffloadPolicy=lambda *, pin_memory: ("cpu", pin_memory),
        fully_shard=shard,
    )
    monkeypatch.setattr(training, "_pytorch", lambda: torch)
    monkeypatch.setattr(
        training, "importlib", SimpleNamespace(import_module=lambda _: fsdp)
    )
    assert offload_model(model, layers=(group, child), mesh="mesh") is model
    assert [module for module, _ in calls] == [child, group, model]
    assert all(
        options
        == {
            "mesh": "mesh",
            "offload_policy": ("cpu", True),
            "reshard_after_forward": True,
        }
        for _, options in calls
    )
    with pytest.raises(ValueError, match="submodules"):
        offload_model(model, layers=(Module(),))
    assert len(calls) == 3
    calls.clear()
    with pytest.raises(ValueError, match="keep_forward_layers"):
        offload_model(model, layers=(group,), keep_forward_layers=(child,))
    assert not calls
    offload_model(model, layers=(group, child), keep_forward_layers=(child,))
    assert [module for module, _ in calls] == [child, group, model]
    assert [options["reshard_after_forward"] for _, options in calls] == [
        False,
        True,
        True,
    ]
    calls.clear()
    with pytest.raises(ValueError, match="resident_layers"):
        offload_model(model, layers=(group,), resident_layers=(child,))
    assert not calls
    offload_model(
        model,
        layers=(group, child),
        resident_layers=(child,),
        keep_forward_layers=(child,),
    )
    assert calls[0] == (child, {"mesh": None, "reshard_after_forward": False})
    assert [module for module, _ in calls] == [child, group, model]
    assert all(options["offload_policy"] == ("cpu", True) for _, options in calls[1:])

    calls.clear()
    with pytest.raises(ValueError, match="choose resident_layers or"):
        offload_model(
            model,
            layers=(group, child),
            resident_layers=(child,),
            resident_state_budget_bytes=80,
        )
    with pytest.raises(ValueError, match="resident_state_budget_bytes"):
        offload_model(model, layers=(group, child), resident_state_budget_bytes=-1)
    assert not calls

    # Wrapping the child first leaves only the frozen tensor in the parent group.
    for budget, resident in ((0, []), (24, [group]), (80, [child]), (104, [child, group])):
        calls.clear()
        offload_model(model, layers=(group, child), resident_state_budget_bytes=budget)
        selected = [module for module, options in calls if "offload_policy" not in options]
        assert selected == resident


def test_trainer_enters_activation_scope_only_in_training(monkeypatch):
    entered = []

    @contextmanager
    def cpu_save(*, pin_memory):
        entered.append(pin_memory)
        try:
            yield
        finally:
            entered.pop()

    class Trainer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def compute_loss(self, model, inputs, **kwargs):
            return list(entered), inputs, kwargs

    torch = SimpleNamespace(
        is_grad_enabled=lambda: True,
        autograd=SimpleNamespace(graph=SimpleNamespace(save_on_cpu=cpu_save)),
    )
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(Trainer=Trainer))
    monkeypatch.setattr(training, "_pytorch", lambda: torch)
    trainer = create_offload_trainer(args="original_args")
    model = SimpleNamespace(training=True)
    assert trainer.compute_loss(model, "inputs", num_items_in_batch=4) == (
        [True],
        "inputs",
        {"num_items_in_batch": 4},
    )
    assert entered == []
    model.training = False
    assert trainer.compute_loss(model, "inputs")[0] == []


def test_create_offload_trainer_injects_zero3_when_missing(monkeypatch):
    captured = {}

    class Trainer:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(Trainer=Trainer))
    args_ns = SimpleNamespace(
        deepspeed=None,
        dataloader_pin_memory=None,
        dataloader_num_workers=2,
        dataloader_persistent_workers=None,
    )
    create_offload_trainer(object(), args_ns)
    assert args_ns.deepspeed["zero_optimization"]["stage"] == 3
    assert args_ns.deepspeed["zero_optimization"]["offload_param"]["device"] == "cpu"
    assert args_ns.dataloader_pin_memory is True
    assert args_ns.dataloader_persistent_workers is True
    assert captured["args"][1] is args_ns


def test_create_offload_trainer_keeps_explicit_deepspeed(monkeypatch):
    class Trainer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(Trainer=Trainer))
    preset = {"zero_optimization": {"stage": 2}}
    args_ns = SimpleNamespace(deepspeed=preset, dataloader_pin_memory=True)
    create_offload_trainer(model=object(), args=args_ns)
    assert args_ns.deepspeed is preset
    assert args_ns.dataloader_pin_memory is True


def test_nested_batch_mapping_keeps_metadata_and_tuple_types():
    class Tensor:
        pass

    class Entry(tuple):
        _fields = ("data", "label")

        def __new__(cls, data, label):
            return tuple.__new__(cls, (data, label))

    tensor = Tensor()
    source = {"pack": [Entry(tensor, "row"), (None, tensor)], "count": 2}
    result = _map_tensors(
        SimpleNamespace(Tensor=Tensor), source, lambda _: "device tensor"
    )
    assert result == {
        "pack": [("device tensor", "row"), (None, "device tensor")],
        "count": 2,
    }
    assert isinstance(result["pack"][0], Entry)


def test_pytorch_import_errors_are_reported(monkeypatch):
    fake = SimpleNamespace()
    monkeypatch.setattr(
        training, "importlib", SimpleNamespace(import_module=lambda _: fake)
    )
    assert training._pytorch() is fake

    for error in (ImportError("missing torch"), OSError("broken torch library")):
        def raise_error(_, error=error):
            raise error

        monkeypatch.setattr(
            training, "importlib", SimpleNamespace(import_module=raise_error)
        )
        with pytest.raises(DeviceUnavailableError, match="working build"):
            training._pytorch()


def test_fsdp_import_failure_is_reported(monkeypatch):
    def missing(_):
        raise ImportError("no fsdp support")

    monkeypatch.setattr(training, "_pytorch", lambda: SimpleNamespace())
    monkeypatch.setattr(training, "importlib", SimpleNamespace(import_module=missing))
    with pytest.raises(DeviceUnavailableError, match="FSDP2 CPUOffloadPolicy"):
        offload_model(object())


class _TreeModule:
    """A minimal module tree for offload_model validation checks."""

    def __init__(self, *children):
        self.children = children

    def modules(self):
        yield self
        for child in self.children:
            yield from child.modules()

    def parameters(self, *, recurse):
        assert not recurse
        return iter(())


def _tree_fsdp(calls=None):
    return SimpleNamespace(
        CPUOffloadPolicy=lambda *, pin_memory: {"pin_memory": pin_memory},
        fully_shard=lambda module, **kwargs: (
            calls.append((module, kwargs)) if calls is not None else None
        )
        or module,
    )


def _tree_torch(initialized=True):
    return SimpleNamespace(
        nn=SimpleNamespace(Module=_TreeModule),
        distributed=SimpleNamespace(is_initialized=lambda: initialized),
    )


def test_offload_model_requires_distributed_and_a_module(monkeypatch):
    torch = _tree_torch(initialized=False)
    monkeypatch.setattr(training, "_pytorch", lambda: torch)
    monkeypatch.setattr(
        training, "importlib", SimpleNamespace(import_module=lambda _: _tree_fsdp())
    )
    with pytest.raises(RuntimeError, match="initialize torch.distributed"):
        offload_model(_TreeModule())
    torch.distributed = SimpleNamespace(is_initialized=lambda: True)
    with pytest.raises(TypeError, match="model must be a PyTorch module"):
        offload_model(object())


def test_layer_selection_must_be_distinct_submodules(monkeypatch):
    child = _TreeModule()
    model = _TreeModule(child)
    monkeypatch.setattr(training, "_pytorch", lambda: _tree_torch())
    monkeypatch.setattr(
        training, "importlib", SimpleNamespace(import_module=lambda _: _tree_fsdp())
    )
    with pytest.raises(ValueError, match="distinct submodules"):
        offload_model(model, layers=(child, child))
    with pytest.raises(ValueError, match="distinct submodules"):
        offload_model(model, layers=(model,))


def test_resident_budget_skips_layers_without_parameters(monkeypatch):
    empty = _TreeModule()
    model = _TreeModule(empty)
    calls = []
    monkeypatch.setattr(training, "_pytorch", lambda: _tree_torch())
    monkeypatch.setattr(
        training,
        "importlib",
        SimpleNamespace(import_module=lambda _: _tree_fsdp(calls)),
    )
    offload_model(model, layers=(empty,), resident_state_budget_bytes=1024)
    assert [module for module, _ in calls] == [empty, model]
    assert all("offload_policy" in options for _, options in calls)


def test_trainer_requires_transformers(monkeypatch):
    monkeypatch.setattr(training, "_pytorch", lambda: SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(DeviceUnavailableError, match="Transformers and Accelerate"):
        create_offload_trainer()


