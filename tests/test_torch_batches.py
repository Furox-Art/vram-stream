"""CPU-only validation checks for open_torch_batches."""

from types import SimpleNamespace

import numpy as np
import pytest

from vram_stream import DeviceUnavailableError, torch_batches


def test_sources_must_be_non_empty_arrays():
    with pytest.raises(ValueError, match="non-empty NumPy array"):
        with torch_batches.open_torch_batches([[1.0, 2.0]], batch_rows=1):
            pytest.fail("a list is not a NumPy array")
    with pytest.raises(ValueError, match="non-empty NumPy array"):
        with torch_batches.open_torch_batches(np.float32(3), batch_rows=1):
            pytest.fail("a scalar array has no rows")
    with pytest.raises(ValueError, match="non-empty NumPy array"):
        with torch_batches.open_torch_batches(np.empty(0, np.float32), batch_rows=1):
            pytest.fail("an empty array has no rows")


@pytest.mark.parametrize(
    "source",
    [
        np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2],
        np.zeros((3, 4), dtype="datetime64[s]"),
    ],
)
def test_sources_must_be_contiguous_and_convertible(source):
    with pytest.raises(ValueError, match="native PyTorch-compatible dtype"):
        with torch_batches.open_torch_batches(source, batch_rows=1):
            pytest.fail("the source layout cannot feed PyTorch batches")


def test_a_cuda_build_is_required(monkeypatch):
    fake = SimpleNamespace(version=SimpleNamespace(cuda=None))
    monkeypatch.setattr(torch_batches, "_cuda_device", lambda _: (fake, 0))
    source = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(DeviceUnavailableError, match="NVIDIA CUDA build"):
        with torch_batches.open_torch_batches(source, batch_rows=1):
            pytest.fail("a non-CUDA PyTorch build cannot stage batches")
