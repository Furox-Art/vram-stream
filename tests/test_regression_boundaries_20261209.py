"""Regression tests for boundary hardening (2026-12-09).

Each test pins a confirmed escape: malformed .npy headers surfacing as
tracebacks, huge ints breaking CLI serialization, validation happening
after allocation, unbounded recursion in batch mapping, and bool/int
strictness drift in training helpers.
"""
from __future__ import annotations

import struct
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from vram_stream import cli, cuda_benchmark, cuda_cache, dataloader, engine, training
from vram_stream.cuda_cache import open_cuda_cache
from vram_stream.planner import plan_matmul
from vram_stream.torch_batches import open_torch_batches


# ---------------------------------------------------------------- CLI errors

def test_cli_closed_stdout_is_clean_error(monkeypatch) -> None:
    class BrokenStdout:
        def write(self, _text):
            raise BrokenPipeError("closed")

        def flush(self):
            raise BrokenPipeError("closed")

    monkeypatch.setattr(cli.sys, "stdout", BrokenStdout())
    assert cli.main(["plan", "--left", "2", "2", "--right", "2", "2"]) == 1


def test_cli_malformed_npy_header_is_clean_error(tmp_path, capsys) -> None:
    left = tmp_path / "left.npy"
    left.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", 4) + b"{bad")
    right = tmp_path / "right.npy"
    np.save(right, np.zeros((1, 1), dtype=np.float32))
    out = tmp_path / "out.npy"
    assert cli.main(["matmul", str(left), str(right), str(out)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("vram-stream:")
    assert "Traceback" not in err
    assert not out.exists()


def test_cli_plan_huge_ints_are_clean_errors(capsys) -> None:
    huge = "9" * 4300
    assert cli.main(
        ["plan", "--left", huge, "1", "--right", "1", huge, "--budget-mib", "1"]
    ) == 1
    assert capsys.readouterr().err.startswith("vram-stream:")
    assert cli.main(
        ["plan", "--left", "2", "2", "--right", "2", "2", "--budget-mib", huge]
    ) == 1
    assert capsys.readouterr().err.startswith("vram-stream:")


def test_cli_matmul_output_too_large_is_clean_error(tmp_path, capsys, monkeypatch) -> None:
    def fake_array(shape):
        return SimpleNamespace(dtype=np.dtype("float32"), shape=shape)

    shapes = iter([(2**32, 1), (1, 2**32)])
    monkeypatch.setattr(cli, "open_memmap", lambda path, mode="r": fake_array(next(shapes)))
    rc = cli.main([
        "matmul", str(tmp_path / "left.npy"), str(tmp_path / "right.npy"),
        str(tmp_path / "out.npy"),
    ])
    assert rc == 1
    err = capsys.readouterr().err
    assert err.startswith("vram-stream:")
    assert "too large" in err


# ---------------------------------------------------------------- validation order

def test_benchmark_device_bound_checked_before_allocation(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("source allocation must not happen")

    monkeypatch.setattr(cuda_benchmark.np, "arange", boom)
    with pytest.raises(ValueError, match="device must be at most"):
        cuda_benchmark.benchmark_cuda_cache(block_bytes=16, blocks=1, device=2**31)


def test_device_bounds_are_consistent_across_surfaces(monkeypatch) -> None:
    source = np.arange(4, dtype=np.float32)
    with pytest.raises(ValueError, match="device must be at most") as excinfo:
        with open_torch_batches(source, batch_rows=1, device=10**5000):
            pass
    assert "Exceeds the limit" not in str(excinfo.value)
    with pytest.raises(ValueError, match="device must be at most") as excinfo:
        with dataloader.prefetch_dataloader([], device=10**5000):
            pass
    assert "Exceeds the limit" not in str(excinfo.value)

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            current_device=lambda: 0,
        )
    )
    monkeypatch.setattr(
        engine.importlib, "import_module", lambda _name: fake_torch
    )
    with pytest.raises(engine.DeviceUnavailableError) as excinfo:
        engine._cuda_device("cuda:" + "9" * 5000)
    assert len(str(excinfo.value)) < 200


def test_auto_device_falls_back_on_runtime_probe_errors(monkeypatch) -> None:
    def broken_import(_name):
        raise RuntimeError("probe boom")

    monkeypatch.setattr(engine.importlib, "import_module", broken_import)
    assert engine._cuda_device("auto") is None
    with pytest.raises(engine.DeviceUnavailableError):
        engine._cuda_device("cuda:0")

    def broken_available():
        raise RuntimeError("cuda probe boom")

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=broken_available))
    monkeypatch.setattr(
        engine.importlib, "import_module", lambda _name: fake_torch
    )
    assert engine._cuda_device("auto") is None
    with pytest.raises(engine.DeviceUnavailableError):
        engine._cuda_device("cuda:0")


def test_info_report_tolerates_missing_torch_version(monkeypatch) -> None:
    fake_torch = SimpleNamespace(
        version=None, cuda=SimpleNamespace(device_count=lambda: 0)
    )
    monkeypatch.setattr(cli, "_cuda_device", lambda _device: (fake_torch, 0))
    report = cli._device_report()
    assert report["gpu_backend"] == "cuda"
    assert report["gpus"] == []


# ---------------------------------------------------------------- dataloader mapping

class _FakeTensor:
    pass


def _fake_torch():
    return SimpleNamespace(Tensor=_FakeTensor)


def test_map_tensors_deep_and_cyclic_batches_are_value_errors() -> None:
    deep: object = _FakeTensor()
    for _ in range(10000):
        deep = [deep]
    with pytest.raises(ValueError, match="nesting|deep|cycl"):
        dataloader._map_tensors(_fake_torch(), deep, lambda t: t)

    cyclic: list = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError, match="nesting|deep|cycl"):
        dataloader._map_tensors(_fake_torch(), cyclic, lambda t: t)

    cyclic_map: dict = {}
    cyclic_map["self"] = cyclic_map
    with pytest.raises(ValueError, match="nesting|deep|cycl"):
        dataloader._map_tensors(_fake_torch(), cyclic_map, lambda t: t)

    holder: list = []
    cyclic_tuple = (holder,)
    holder.append(cyclic_tuple)
    with pytest.raises(ValueError, match="nesting|deep|cycl"):
        dataloader._map_tensors(_fake_torch(), cyclic_tuple, lambda t: t)


def test_map_tensors_shared_subbatch_still_maps() -> None:
    shared = [_FakeTensor()]
    result = dataloader._map_tensors(
        _fake_torch(), [shared, shared], lambda t: "mapped"
    )
    assert result == [["mapped"], ["mapped"]]


# ---------------------------------------------------------------- cache slots

def test_cache_slot_cap_checked_before_allocation(monkeypatch) -> None:
    import ctypes as ct

    from test_cuda_workspace import _set_pointer

    calls: list[str] = []

    class FakeCuda:
        def call(self, name, *args):
            calls.append(name)
            if name == "cuMemGetInfo_v2":
                _set_pointer(args[0], ct.c_size_t, 2**40)
                _set_pointer(args[1], ct.c_size_t, 2**40)

    @contextmanager
    def fake_context(device):
        yield FakeCuda(), 0

    monkeypatch.setattr(cuda_cache, "_device_context", fake_context)
    with pytest.raises(ValueError, match="slot"):
        with open_cuda_cache(b"x" * 70000, block_bytes=1, slots=70000):
            pass
    assert "cuMemAlloc_v2" not in calls


# ---------------------------------------------------------------- training strictness

@pytest.mark.parametrize("bad", ["false", 1, 0, None, []])
def test_pin_memory_requires_bool(bad) -> None:
    with pytest.raises(TypeError, match="pin_memory must be a bool"):
        training.zero3_cpu_offload_config(pin_memory=bad)
    with pytest.raises(TypeError, match="pin_memory must be a bool"):
        training.offload_activations(pin_memory=bad)
    with pytest.raises(TypeError, match="pin_activations must be a bool"):
        training.create_offload_trainer(pin_activations=bad)


# ---------------------------------------------------------------- exotic objects

class _BadIndex:
    def __index__(self):
        raise OverflowError("boom")


class _BadBuffer:
    def __buffer__(self, flags):
        raise OverflowError("boom")


def test_exotic_index_and_buffer_errors_are_converted() -> None:
    with pytest.raises(TypeError, match="budget_bytes must be an integer"):
        plan_matmul((1, 1), (1, 1), budget_bytes=_BadIndex())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="contiguous CPU buffer"):
        with open_cuda_cache(_BadBuffer(), block_bytes=4, slots=1):  # type: ignore[arg-type]
            pass


# ---------------------------------------------------------------- lockstep

def test_python_and_npm_versions_match() -> None:
    import json
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    package = json.loads((root / "package.json").read_text(encoding="utf-8"))
    assert package["version"] == pyproject["project"]["version"]
