"""Real-device and real-library checks for training offload.

Run the CUDA checks on a GPU machine with:

    VRAM_STREAM_TEST_CUDA=1 python -m pytest hardware_tests -q -rs

Run the real Hugging Face Trainer comparison (CPU is enough) with:

    VRAM_STREAM_TEST_TRAINER=1 python -m pytest hardware_tests -q -rs

Run the ZeRO-3 check on an NVIDIA machine with DeepSpeed installed:

    VRAM_STREAM_TEST_DEEPSPEED=1 torchrun --standalone --nproc-per-node=1 \
      -m pytest -q -s hardware_tests/test_training_hardware.py

These tests are excluded from the default CPU suite because pytest only
collects ``testpaths = ["tests"]``.
"""

import json
import math
import os
from contextlib import nullcontext
from copy import deepcopy
from time import perf_counter

import pytest

from vram_stream import (
    create_offload_trainer,
    offload_activations,
    offload_model,
    prefetch_dataloader,
    zero3_cpu_offload_config,
)


@pytest.mark.skipif(
    os.environ.get("VRAM_STREAM_TEST_CUDA") != "1",
    reason="set VRAM_STREAM_TEST_CUDA=1 for NVIDIA GPU tests",
)
def test_nested_dataloader_on_cuda_hardware():
    torch = pytest.importorskip("torch")
    items = [
        {
            "values": (torch.arange(3) + number, {"label": torch.tensor(number)}),
            "name": f"row-{number}",
        }
        for number in range(5)
    ]
    loader = torch.utils.data.DataLoader(items, batch_size=2, pin_memory=True)
    expected = list(loader)
    with prefetch_dataloader(loader) as batches:
        actual = list(batches)
    assert len(actual) == len(expected) == 3
    for received, reference in zip(actual, expected, strict=True):
        assert received["values"][0].is_cuda
        assert received["values"][1]["label"].is_cuda
        assert received["name"] == reference["name"]
        torch.testing.assert_close(received["values"][0].cpu(), reference["values"][0])
        torch.testing.assert_close(
            received["values"][1]["label"].cpu(), reference["values"][1]["label"]
        )
    with prefetch_dataloader(loader) as batches:
        next(batches)


@pytest.mark.skipif(
    os.environ.get("VRAM_STREAM_TEST_CUDA") != "1",
    reason="set VRAM_STREAM_TEST_CUDA=1 for NVIDIA GPU tests",
)
def test_training_offload_on_cuda_hardware(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.distributed.device_mesh import init_device_mesh

    torch.cuda.set_device(0)
    torch.manual_seed(8)
    width = 768
    model = torch.nn.Sequential(
        *[
            torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.GELU())
            for _ in range(4)
        ]
    )
    inputs = torch.randn(16, width, device="cuda")
    targets = torch.randn_like(inputs)
    warmup_steps = 4
    steps = 24

    def train(network, *, activation_offload, check_forward=None):
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.001, foreach=False)

        def step(check_layout=None):
            optimizer.zero_grad(set_to_none=True)
            with offload_activations() if activation_offload else nullcontext():
                loss = torch.nn.functional.mse_loss(network(inputs), targets)
            if check_layout is not None:
                check_layout()
            loss.backward()
            optimizer.step()
            return loss.detach()

        step(check_forward)
        for _ in range(warmup_steps - 1):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        losses = [step() for _ in range(steps)]
        torch.cuda.synchronize()
        stats = {
            "ms_per_step": round((perf_counter() - start) * 1000 / steps, 3),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3),
        }
        return torch.stack(losses).cpu(), stats, optimizer

    baseline = deepcopy(model).cuda()
    reference_loss, reference_stats, reference_optimizer = train(
        baseline, activation_offload=False
    )
    reference_weights = [value.detach().cpu() for value in baseline.parameters()]
    del baseline, reference_optimizer
    torch.cuda.empty_cache()

    def train_offloaded(mesh, *, keep_last, resident_last=0):
        network = deepcopy(model)
        layers = list(network.children())
        kept = layers[len(layers) - keep_last :]
        resident = layers[len(layers) - resident_last :]
        budget = sum(
            4 * parameter.numel() * parameter.element_size()
            for layer in resident
            for parameter in layer.parameters()
        )
        offload_model(
            network,
            layers=layers,
            keep_forward_layers=kept,
            resident_state_budget_bytes=budget,
            mesh=mesh,
        )

        def check_forward():
            for layer in layers:
                parameter = next(layer.parameters())
                if layer in kept or layer in resident:
                    assert parameter.device.type == "cuda"
                else:
                    assert parameter.to_local().device.type == "cpu"

        loss, stats, optimizer = train(
            network, activation_offload=True, check_forward=check_forward
        )
        torch.testing.assert_close(loss, reference_loss, rtol=1e-4, atol=1e-5)
        placed_parameters = (
            (parameter, "cuda" if layer in resident else "cpu")
            for layer in layers
            for parameter in layer.parameters()
        )
        for (actual, device), expected in zip(
            placed_parameters, reference_weights, strict=True
        ):
            local = actual.to_local()
            assert local.device.type == device
            assert actual.grad.to_local().device.type == device
            state = optimizer.state[actual]
            assert state["exp_avg"].to_local().device.type == device
            assert state["exp_avg_sq"].to_local().device.type == device
            torch.testing.assert_close(
                local.cpu(), expected, rtol=1e-4, atol=2e-6
            )
        return stats

    torch.distributed.init_process_group(
        backend="nccl",
        rank=0,
        world_size=1,
        init_method=(tmp_path / "torch-rendezvous").as_uri(),
    )
    try:
        mesh = init_device_mesh("cuda", (1,))
        offload_stats = train_offloaded(mesh, keep_last=0)
        torch.cuda.empty_cache()
        retained_stats = train_offloaded(mesh, keep_last=2)
        torch.cuda.empty_cache()
        mixed_stats = train_offloaded(mesh, keep_last=2, resident_last=2)
        print(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(0),
                    "steps": steps,
                    "warmup_steps": warmup_steps,
                    "baseline": reference_stats,
                    "cpu_offload": offload_stats,
                    "cpu_offload_keep_last_two": retained_stats,
                    "two_gpu_resident_groups": mixed_stats,
                    "matching_training": True,
                }
            )
        )
    finally:
        torch.distributed.destroy_process_group()


def _tiny_trainer_inputs(torch):
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 1)

        def forward(self, features, labels):
            output = self.linear(features)
            return {
                "loss": torch.nn.functional.mse_loss(output, labels),
                "logits": output,
            }

    dataset = [
        {"features": torch.ones(2) * number, "labels": torch.ones(1) * number}
        for number in range(8)
    ]
    return TinyModel(), dataset


@pytest.mark.skipif(
    os.environ.get("VRAM_STREAM_TEST_TRAINER") != "1",
    reason="set VRAM_STREAM_TEST_TRAINER=1 to exercise installed Trainer dependencies",
)
def test_real_hugging_face_trainer(tmp_path):
    import torch
    from transformers import Trainer, TrainingArguments

    def arguments(name):
        return TrainingArguments(
            output_dir=str(tmp_path / name),
            max_steps=2,
            report_to=[],
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            dataloader_pin_memory=torch.cuda.is_available(),
            save_strategy="no",
            disable_tqdm=True,
            seed=7,
        )

    torch.manual_seed(7)
    initial, dataset = _tiny_trainer_inputs(torch)
    baseline = Trainer(
        model=deepcopy(initial), args=arguments("baseline"), train_dataset=dataset
    )
    trainer = create_offload_trainer(
        model=deepcopy(initial),
        args=arguments("offload"),
        train_dataset=dataset,
        pin_activations=torch.cuda.is_available(),
    )
    expected = baseline.train()
    actual = trainer.train()
    assert trainer.state.global_step == 2
    assert math.isfinite(actual.training_loss)
    assert actual.training_loss == pytest.approx(expected.training_loss)
    for reference, updated in zip(
        baseline.model.parameters(), trainer.model.parameters(), strict=True
    ):
        torch.testing.assert_close(reference, updated)
    assert any(
        not torch.equal(first.detach().cpu(), updated.detach().cpu())
        for first, updated in zip(
            initial.parameters(), trainer.model.parameters(), strict=True
        )
    )
    print(
        json.dumps(
            {
                "device": str(trainer.args.device),
                "steps": actual.global_step,
                "trainer_loss": actual.training_loss,
                "matching_weights": True,
            }
        )
    )


@pytest.mark.skipif(
    os.environ.get("VRAM_STREAM_TEST_DEEPSPEED") != "1",
    reason="set VRAM_STREAM_TEST_DEEPSPEED=1 and launch with torchrun for a CUDA ZeRO-3 check",
)
def test_real_deepspeed_zero3_on_cuda(tmp_path):
    import torch
    from transformers import TrainingArguments

    assert torch.cuda.is_available(), "the ZeRO-3 check requires a CUDA device"
    initialized_before = torch.distributed.is_initialized()
    try:
        profile = zero3_cpu_offload_config(bucket_elements=4096)
        profile["zero_optimization"]["stage3_param_persistence_threshold"] = 0
        args = TrainingArguments(
            output_dir=str(tmp_path / "zero3"),
            deepspeed=profile,
            max_steps=2,
            report_to=[],
            per_device_train_batch_size=2,
            save_strategy="no",
            disable_tqdm=True,
            seed=7,
        )
        model, dataset = _tiny_trainer_inputs(torch)
        trainer = create_offload_trainer(model=model, args=args, train_dataset=dataset)
        result = trainer.train()
        engine = trainer.model_wrapped
        assert engine.zero_optimization_stage() == 3
        assert result.global_step == 2 and math.isfinite(result.training_loss)
        parameters = list(engine.module.parameters())
        assert parameters and all(
            parameter.ds_tensor.device.type == "cpu" for parameter in parameters
        )
        shards = engine.optimizer.fp32_partitioned_groups_flat
        assert shards and all(shard.device.type == "cpu" for shard in shards)
        print(
            json.dumps(
                {
                    "device": str(trainer.args.device),
                    "steps": result.global_step,
                    "zero_stage": 3,
                    "cpu_parameter_shards": len(parameters),
                    "cpu_optimizer_shards": len(shards),
                }
            )
        )
    finally:
        if not initialized_before and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
