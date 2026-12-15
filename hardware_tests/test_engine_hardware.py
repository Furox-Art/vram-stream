"""Real-device check for the tiled CUDA matrix product.

Needs a CUDA or ROCm PyTorch device. Run it explicitly on a GPU machine:

    python -m pytest hardware_tests -q -rs

The test skips when ``torch.cuda.is_available()`` is False.
"""

import numpy as np
import pytest

from vram_stream import matmul


def test_gpu_hardware():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm device")
    rng = np.random.default_rng(3)
    left = rng.normal(size=(37, 43))
    right = rng.normal(size=(43, 29))
    result = matmul(left, right, device="cuda:0", budget_bytes=1024)
    assert result.device == "cuda:0"
    assert result.plan.tile_bytes <= 1024
    np.testing.assert_allclose(result.output, left @ right, rtol=1e-10, atol=1e-10)


def test_gpu_hardware_float16():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm device")
    rng = np.random.default_rng(4)
    left = (rng.normal(size=(37, 43)) * 0.1).astype(np.float16)
    right = (rng.normal(size=(43, 29)) * 0.1).astype(np.float16)
    result = matmul(left, right, device="cuda:0", budget_bytes=4096)
    assert result.device == "cuda:0"
    assert result.output.dtype == np.float16
    expected = left.astype(np.float32) @ right.astype(np.float32)
    np.testing.assert_allclose(
        result.output.astype(np.float32), expected, rtol=2e-2, atol=5e-3
    )
