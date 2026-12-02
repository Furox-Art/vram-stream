"""Real-device check for VRAM and GPU-mapped system RAM.

Needs an NVIDIA GPU with the CUDA driver. Run it explicitly on a GPU machine:

    VRAM_STREAM_TEST_CUDA=1 python -m pytest hardware_tests -q -rs
"""

import os

import pytest

from vram_stream import cuda_workspace

pytestmark = pytest.mark.skipif(
    os.environ.get("VRAM_STREAM_TEST_CUDA") != "1",
    reason="set VRAM_STREAM_TEST_CUDA=1 to run this on a CUDA device",
)


def test_mapped_ram_on_cuda_hardware():
    report = cuda_workspace.verify_cuda_workspace(vram_bytes=2**20, ram_bytes=2**20)
    assert report["verified"]
    assert report["words_verified_per_region"] == 2
