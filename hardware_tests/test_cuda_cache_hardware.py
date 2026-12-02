"""Real-device checks for the CUDA read cache and benchmark.

These tests need an NVIDIA GPU with the CUDA driver and CUDA PyTorch.
Run them explicitly on a GPU machine:

    VRAM_STREAM_TEST_CUDA=1 python -m pytest hardware_tests -q -rs

They are excluded from the default CPU suite because pytest only collects
``testpaths = ["tests"]``.
"""

import os

import numpy as np
import pytest

from vram_stream import torch_batches
from vram_stream.cuda_benchmark import benchmark_cuda_cache

pytestmark = pytest.mark.skipif(
    os.environ.get("VRAM_STREAM_TEST_CUDA") != "1",
    reason="set VRAM_STREAM_TEST_CUDA=1 to run this on a CUDA device",
)


def test_benchmark_on_cuda_hardware():
    report = benchmark_cuda_cache(block_bytes=2**20, blocks=3, slots=2, passes=2)
    assert report["verified"]


def test_torch_training_on_cuda_hardware():
    torch = pytest.importorskip("torch")
    torch.manual_seed(3)
    source = np.random.default_rng(3).normal(size=(11, 4)).astype(np.float32)
    model = torch.nn.Linear(3, 1).cuda()
    baseline = torch.nn.Linear(3, 1).cuda()
    baseline.load_state_dict(model.state_dict())

    def train(net, batches):
        optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
        for batch in batches:
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(net(batch[:, :3]), batch[:, 3:])
            loss.backward()
            optimizer.step()

    train(baseline, torch.from_numpy(source).cuda().split(4))
    with torch_batches.open_torch_batches(source, batch_rows=4, slots=2) as batches:
        train(model, batches)
    for actual, expected in zip(model.parameters(), baseline.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)
