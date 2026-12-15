import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vram_stream import DeviceUnavailableError, engine, matmul, plan_matmul


def test_skewed_plan_fits_and_reduces_traffic():
    plan = plan_matmul((2, 150), (150, 100), dtype="float64", budget_bytes=4096)

    def traffic(r, c):
        return 2 * 150 * (-(-100 // c)) + 150 * 100 * (-(-2 // r)) + 2 * 100

    # The traffic-aware search shrinks the inner tile to widen the column
    # tile; the previous cube-edge tile was (2, 20, 20) at 3840 bytes.
    assert (plan.tile_rows, plan.tile_inner, plan.tile_columns) == (2, 3, 100)
    assert plan.tile_bytes == 4048
    assert plan.tile_bytes <= 4096
    assert traffic(plan.tile_rows, plan.tile_columns) < traffic(2, 20)
    assert plan.full_matrix_bytes == (2 * 150 + 150 * 100 + 2 * 100) * 8


def test_rectangular_plan_reduces_traffic():
    plan = plan_matmul(
        (8192, 1024), (1024, 8192), dtype="float32", budget_bytes=32 * 2**20
    )

    def traffic(r, c):
        return (
            8192 * 1024 * (-(-8192 // c)) + 1024 * 8192 * (-(-8192 // r)) + 8192 * 8192
        )

    # The previous cube-edge tile was (2048, 1024, 2048).
    assert (plan.tile_rows, plan.tile_inner, plan.tile_columns) == (2731, 170, 2731)
    assert plan.tile_bytes <= 32 * 2**20
    assert traffic(plan.tile_rows, plan.tile_columns) < traffic(2048, 2048)


@pytest.mark.parametrize("budget", [0, -1, 11])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match="budget_bytes"):
        plan_matmul((2, 3), (3, 2), budget_bytes=budget)


@pytest.mark.parametrize("budget", [True, np.bool_(True), 3.5])
def test_budget_requires_an_integer(budget):
    with pytest.raises(TypeError, match="budget_bytes"):
        plan_matmul((2, 3), (3, 2), budget_bytes=budget)


def test_incompatible_shapes():
    with pytest.raises(ValueError, match="inner dimensions"):
        plan_matmul((2, 3), (4, 2))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cpu_blocks_accept_strided_read_only_inputs(dtype):
    rng = np.random.default_rng(1)
    left = rng.normal(size=(18, 13)).astype(dtype)[::2, ::-1]
    right = rng.normal(size=(13, 22)).astype(dtype)[:, ::2]
    left.flags.writeable = False
    right.flags.writeable = False
    output = np.empty((9, 11), dtype=dtype, order="F")
    result = matmul(left, right, out=output, device="cpu", budget_bytes=256)
    assert result.output is output
    assert result.device == "cpu"
    assert result.plan.tile_bytes <= 256
    assert result.plan.tile_inner < left.shape[1]
    np.testing.assert_allclose(result.output, left @ right, rtol=1e-5, atol=1e-6)


def test_float16_cpu_and_plan_accounting():
    plan = plan_matmul((4, 6), (6, 3), dtype="float16", budget_bytes=4096)
    assert plan.tile_bytes == (24 + 18) * 2 + 12 * 4
    rng = np.random.default_rng(5)
    left = (rng.normal(size=(9, 11)) * 0.1).astype(np.float16)
    right = (rng.normal(size=(11, 7)) * 0.1).astype(np.float16)
    result = matmul(left, right, device="cpu", budget_bytes=256)
    assert result.output.dtype == np.float16
    expected = left.astype(np.float32) @ right.astype(np.float32)
    np.testing.assert_allclose(
        result.output.astype(np.float32), expected, rtol=2e-2, atol=5e-3
    )


def test_gpu_float16_blocks_accumulate_in_float32(monkeypatch):
    def empty(shape, *, device=None, dtype=None, pin_memory=False):
        return FakeTensor(np.empty(shape, dtype=dtype))

    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        device=lambda _: nullcontext(),
        mem_get_info=lambda _: (10**9, 10**9),
        OutOfMemoryError=RuntimeError,
        empty_cache=lambda: None,
        synchronize=lambda *args, **kwargs: None,
        Event=FakeEvent,
    )
    fake = SimpleNamespace(
        cuda=cuda,
        from_numpy=FakeTensor,
        empty=empty,
        device=lambda *args: args,
        inference_mode=nullcontext,
    )
    monkeypatch.setattr(
        engine, "importlib", SimpleNamespace(import_module=lambda _: fake)
    )
    rng = np.random.default_rng(6)
    left = (rng.normal(size=(13, 17)) * 0.1).astype(np.float16)
    right = (rng.normal(size=(17, 9)) * 0.1).astype(np.float16)
    result = matmul(left, right, device="cuda:1", budget_bytes=4096)
    assert result.device == "cuda:1"
    assert result.output.dtype == np.float16
    expected = left.astype(np.float32) @ right.astype(np.float32)
    np.testing.assert_allclose(
        result.output.astype(np.float32), expected, rtol=2e-2, atol=5e-3
    )


@pytest.mark.parametrize(
    "shapes", [((3, 0), (0, 4)), ((0, 2), (2, 4)), ((3, 2), (2, 0))]
)
def test_empty_matrices(shapes):
    left, right = (np.empty(shape, dtype=np.float32) for shape in shapes)
    result = matmul(left, right, device="cpu", budget_bytes=1)
    assert result.plan.tile_bytes == 0
    np.testing.assert_array_equal(result.output, left @ right)


def test_input_and_output_validation(tmp_path):
    left = np.ones((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="float32 or float64"):
        matmul(left.astype(np.int64), left, device="cpu")
    with pytest.raises(ValueError, match="same dtype"):
        matmul(left, left.astype(np.float64), device="cpu")
    with pytest.raises(ValueError, match="share memory"):
        matmul(left, left, out=left, device="cpu")
    path = tmp_path / "array.npy"
    np.save(path, left)
    source = np.load(path, mmap_mode="r")
    output = np.load(path, mmap_mode="r+")
    with pytest.raises(ValueError, match="map a file"):
        matmul(source, left, out=output, device="cpu")


def test_auto_cpu_when_torch_is_missing(monkeypatch):
    def unavailable(_):
        raise ModuleNotFoundError("torch")

    monkeypatch.setattr(engine, "importlib", SimpleNamespace(import_module=unavailable))
    values = np.eye(2, dtype=np.float32)
    assert matmul(values, values).device == "cpu"
    with pytest.raises(DeviceUnavailableError, match="PyTorch"):
        matmul(values, values, device="cuda:0")


class FakeEvent:
    """Instantaneous event double for the async D2H copy-out."""

    def record(self):
        pass

    def synchronize(self):
        pass


class FakeTensor:
    """NumPy-backed tensor operations used to test the GPU loop on CI."""

    def __init__(self, array):
        self.array = array
        self.dtype = array.dtype

    def __getitem__(self, key):
        return FakeTensor(self.array[key])

    def copy_(self, source, *, non_blocking=False):
        np.copyto(self.array, source.array)

    def numpy(self):
        return self.array

    def zero_(self):
        self.array.fill(0)

    def addmm_(self, left, right):
        self.array += left.array @ right.array

    def __matmul__(self, other):
        return FakeTensor(self.array @ other.array)

    def add_(self, other):
        self.array += other.array
        return self


def test_gpu_blocks_and_allocator_retry(monkeypatch):
    class OutOfMemoryError(RuntimeError):
        pass

    allocations = []
    cleared = []

    def empty(shape, *, device=None, dtype=None, pin_memory=False):
        if pin_memory:
            return FakeTensor(np.empty(shape, dtype=dtype))
        assert device == ("cuda", 1)
        if len(allocations) == 1 and not cleared:
            raise OutOfMemoryError("simulated OOM")
        array = np.empty(shape, dtype=dtype)
        allocations.append(array.nbytes)
        return FakeTensor(array)

    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        device=lambda _: nullcontext(),
        mem_get_info=lambda _: (500, 1000),
        OutOfMemoryError=OutOfMemoryError,
        empty_cache=lambda: cleared.append(True),
        synchronize=lambda *args, **kwargs: None,
        Event=FakeEvent,
    )
    fake = SimpleNamespace(
        cuda=cuda,
        from_numpy=FakeTensor,
        empty=empty,
        device=lambda *args: args,
        inference_mode=nullcontext,
    )
    monkeypatch.setattr(
        engine, "importlib", SimpleNamespace(import_module=lambda _: fake)
    )
    rng = np.random.default_rng(2)
    left = rng.normal(size=(7, 9))[:, ::-1]
    left.flags.writeable = False
    right = rng.normal(size=(9, 5))
    result = matmul(left, right, device="cuda:1", budget_bytes=1024)
    assert result.device == "cuda:1"
    assert result.oom_retries == 1
    assert sum(allocations[1:]) == result.plan.tile_bytes <= 200
    np.testing.assert_allclose(result.output, left @ right, rtol=1e-12, atol=1e-12)


def test_shapes_must_be_two_dimensional():
    with pytest.raises(ValueError, match="left matrix must be two-dimensional"):
        plan_matmul((2, 3, 4), (4, 2))
    with pytest.raises(ValueError, match="right matrix must be two-dimensional"):
        plan_matmul((2, 3), (3,))


@pytest.mark.parametrize("device", ["gpu", None, "cuda:", "CUDA:0", ""])
def test_invalid_device_names_are_rejected(device):
    values = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError, match="device must be"):
        matmul(values, values, device=device)


@pytest.mark.parametrize("error_type", [ImportError, OSError])
def test_auto_cpu_when_torch_cannot_load(monkeypatch, error_type):
    def broken(_):
        raise error_type("the torch build cannot load")

    monkeypatch.setattr(engine, "importlib", SimpleNamespace(import_module=broken))
    values = np.eye(2, dtype=np.float32)
    assert matmul(values, values).device == "cpu"
    with pytest.raises(DeviceUnavailableError, match="PyTorch"):
        matmul(values, values, device="cuda")


def test_auto_cpu_without_a_cuda_device(monkeypatch):
    fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(
        engine, "importlib", SimpleNamespace(import_module=lambda _: fake)
    )
    values = np.eye(2, dtype=np.float32)
    assert matmul(values, values).device == "cpu"
    with pytest.raises(DeviceUnavailableError, match="could not find"):
        matmul(values, values, device="cuda:0")


def test_unavailable_gpu_index(monkeypatch):
    fake = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
    )
    monkeypatch.setattr(
        engine, "importlib", SimpleNamespace(import_module=lambda _: fake)
    )
    values = np.eye(2, dtype=np.float32)
    with pytest.raises(DeviceUnavailableError, match="GPU index 3"):
        matmul(values, values, device="cuda:3")


def test_current_device_selected_without_an_index(monkeypatch):
    fake = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            current_device=lambda: 1,
        )
    )
    monkeypatch.setattr(
        engine, "importlib", SimpleNamespace(import_module=lambda _: fake)
    )
    assert engine._cuda_device("cuda") == (fake, 1)


def test_inputs_must_be_numpy_arrays():
    right = np.ones((2, 2), dtype=np.float32)
    with pytest.raises(TypeError, match="left and right"):
        matmul([[1.0, 1.0]], right, device="cpu")
    with pytest.raises(TypeError, match="left and right"):
        matmul(right, "right", device="cpu")


def test_output_type_shape_and_layout_are_validated():
    left = np.ones((4, 3), dtype=np.float32)
    right = np.ones((3, 2), dtype=np.float32)
    with pytest.raises(TypeError, match="out must be a NumPy array"):
        matmul(left, right, out=[[0.0, 0.0]] * 4, device="cpu")
    with pytest.raises(ValueError, match="result shape and dtype"):
        matmul(left, right, out=np.empty((4, 3), dtype=np.float32), device="cpu")
    with pytest.raises(ValueError, match="result shape and dtype"):
        matmul(left, right, out=np.empty((4, 2), dtype=np.float64), device="cpu")
    readonly = np.empty((4, 2), dtype=np.float32)
    readonly.flags.writeable = False
    with pytest.raises(ValueError, match="writable and contiguous"):
        matmul(left, right, out=readonly, device="cpu")
    strided = np.empty((4, 4), dtype=np.float32)[:, ::2]
    with pytest.raises(ValueError, match="writable and contiguous"):
        matmul(left, right, out=strided, device="cpu")


def test_output_hardlink_of_an_input_is_rejected(tmp_path):
    left = np.ones((4, 2), dtype=np.float32)
    right = np.ones((2, 2), dtype=np.float32)
    np.save(tmp_path / "left.npy", left)
    np.save(tmp_path / "right.npy", right)
    os.link(tmp_path / "left.npy", tmp_path / "alias.npy")
    source = np.load(tmp_path / "alias.npy", mmap_mode="r")
    output = np.load(tmp_path / "left.npy", mmap_mode="r+")
    with pytest.raises(ValueError, match="map a file"):
        matmul(source, right, out=output, device="cpu")


def test_mapped_outputs_without_samefile_support_are_computed(tmp_path, monkeypatch):
    left = np.arange(36, dtype=np.float32).reshape(12, 3)
    right = np.arange(48, dtype=np.float32).reshape(3, 16)
    paths = [tmp_path / f"{name}.npy" for name in ("left", "right", "result")]
    for path, array in zip(
        paths, (left, right, np.zeros((12, 16), dtype=np.float32)), strict=True
    ):
        np.save(path, array)

    def samefile_unavailable(self, other):
        raise OSError("the filesystem cannot compare the files")

    monkeypatch.setattr(Path, "samefile", samefile_unavailable)
    source = np.load(paths[0], mmap_mode="r")
    right_map = np.load(paths[1], mmap_mode="r")
    output = np.load(paths[2], mmap_mode="r+")
    result = matmul(source, right_map, out=output, device="cpu", budget_bytes=64)
    assert result.output is output
    np.testing.assert_allclose(np.load(paths[2]), left @ right, rtol=1e-6)


def test_mapped_output_accepts_inputs_that_map_no_file(tmp_path):
    left = np.arange(36, dtype=np.float32).reshape(12, 3)
    right = np.arange(48, dtype=np.float32).reshape(3, 16)
    path = tmp_path / "result.npy"
    np.save(path, np.zeros((12, 16), dtype=np.float32))
    output = np.load(path, mmap_mode="r+")
    result = matmul(left, right, out=output, device="cpu", budget_bytes=64)
    assert result.output is output
    np.testing.assert_allclose(np.load(path), left @ right, rtol=1e-6)


def test_gpu_with_too_little_free_memory_is_rejected(monkeypatch):
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        device=lambda _: nullcontext(),
        mem_get_info=lambda _: (2, 10),
    )
    fake = SimpleNamespace(cuda=cuda, inference_mode=nullcontext)
    monkeypatch.setattr(
        engine, "importlib", SimpleNamespace(import_module=lambda _: fake)
    )
    values = np.ones((2, 2), dtype=np.float64)
    with pytest.raises(RuntimeError, match="insufficient free memory"):
        matmul(values, values, device="cuda:0", budget_bytes=1024)


def test_persistent_oom_stops_at_the_minimum_tile(monkeypatch):
    class OutOfMemoryError(RuntimeError):
        pass

    cleared = []

    def empty(shape, *, device=None, dtype=None, pin_memory=False):
        if pin_memory:
            return FakeTensor(np.empty(shape, dtype=dtype))
        raise OutOfMemoryError("simulated OOM")

    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        device=lambda _: nullcontext(),
        mem_get_info=lambda _: (4096, 8192),
        OutOfMemoryError=OutOfMemoryError,
        empty_cache=lambda: cleared.append(True),
        synchronize=lambda *args, **kwargs: None,
        Event=FakeEvent,
    )
    fake = SimpleNamespace(
        cuda=cuda,
        from_numpy=FakeTensor,
        empty=empty,
        device=lambda *args: args,
        inference_mode=nullcontext,
    )
    monkeypatch.setattr(
        engine, "importlib", SimpleNamespace(import_module=lambda _: fake)
    )
    left = np.ones((2, 3), dtype=np.float32)
    right = np.ones((3, 2), dtype=np.float32)
    with pytest.raises(OutOfMemoryError, match="simulated OOM"):
        matmul(left, right, device="cuda:0", budget_bytes=1024)
    # Two cache clears: the traffic-aware planner fills the halved 32-byte
    # budget with a (2, 1, 2) tile above the 12-byte minimum, so only the
    # next retry at the minimum tile fails without clearing again.
    assert cleared == [True, True]


def test_gpu_pinned_staging_falls_back_to_pageable(monkeypatch):
    class OutOfMemoryError(RuntimeError):
        pass

    def empty(shape, *, device=None, dtype=None, pin_memory=False):
        if pin_memory:
            raise RuntimeError("pinning unavailable")
        return FakeTensor(np.empty(shape, dtype=dtype))

    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        device=lambda _: nullcontext(),
        mem_get_info=lambda _: (10**9, 10**9),
        OutOfMemoryError=OutOfMemoryError,
        empty_cache=lambda: None,
        synchronize=lambda *args, **kwargs: None,
        Event=FakeEvent,
    )
    fake = SimpleNamespace(
        cuda=cuda,
        from_numpy=FakeTensor,
        empty=empty,
        device=lambda *args: args,
        inference_mode=nullcontext,
    )
    monkeypatch.setattr(
        engine, "importlib", SimpleNamespace(import_module=lambda _: fake)
    )
    rng = np.random.default_rng(3)
    left = rng.normal(size=(5, 7))
    right = rng.normal(size=(7, 4))
    result = matmul(left, right, device="cuda:0", budget_bytes=4096)
    assert result.device == "cuda:0"
    np.testing.assert_allclose(result.output, left @ right, rtol=1e-12, atol=1e-12)


def test_matmul_zero_inner_dimension_yields_zeros() -> None:
    left = np.empty((2, 0), dtype=np.float32)
    right = np.empty((0, 3), dtype=np.float32)
    result = matmul(left, right, device="cpu", budget_bytes=1024)
    np.testing.assert_array_equal(result.output, np.zeros((2, 3), dtype=np.float32))


def test_numpy_matmul_zero_inner_dimension_fills_zero() -> None:
    # The public matmul() shortcut handles empty output plans itself; the
    # tiled kernel must still zero its destination when called directly
    # with an empty inner dimension.
    left = np.empty((2, 0), dtype=np.float32)
    right = np.empty((0, 3), dtype=np.float32)
    out = np.full((2, 3), 7.0, dtype=np.float32)
    plan = engine.plan_matmul((2, 0), (0, 3), dtype=np.float32, budget_bytes=1024)
    engine._numpy_matmul(left, right, out, plan)
    np.testing.assert_array_equal(out, np.zeros((2, 3), dtype=np.float32))


def _install_fake_torch(monkeypatch, *, tensor=FakeTensor, event=FakeEvent):
    def empty(shape, *, device=None, dtype=None, pin_memory=False):
        return tensor(np.empty(shape, dtype=dtype))

    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        device=lambda _: nullcontext(),
        mem_get_info=lambda _: (10**9, 10**9),
        OutOfMemoryError=RuntimeError,
        empty_cache=lambda: None,
        synchronize=lambda *args, **kwargs: None,
        Event=event,
    )
    fake = SimpleNamespace(
        cuda=cuda,
        from_numpy=tensor,
        empty=empty,
        device=lambda *args: args,
        inference_mode=nullcontext,
    )
    monkeypatch.setattr(
        engine, "importlib", SimpleNamespace(import_module=lambda _: fake)
    )


@pytest.mark.parametrize("case", ["both-strided", "only-left", "only-right", "neither"])
def test_gpu_staging_contiguity_combinations(monkeypatch, case):
    rng = np.random.default_rng(7)
    if case == "both-strided":
        left = rng.normal(size=(9, 22))[:, ::2]
        right = rng.normal(size=(11, 28))[:, ::2]
        budget = 256
    elif case == "only-left":
        # A single right column keeps every right tile contiguous.
        left = rng.normal(size=(12, 24))[:, ::2]
        right = rng.normal(size=(12, 1))
        budget = 512
    elif case == "only-right":
        # A single inner column keeps every left tile contiguous.
        left = rng.normal(size=(12, 1))
        right = rng.normal(size=(1, 24))[:, ::-1]
        budget = 256
    else:
        # One inner column keeps every tile contiguous.
        left = rng.normal(size=(12, 1))
        right = rng.normal(size=(1, 24))
        budget = 256
    _install_fake_torch(monkeypatch)
    result = matmul(left, right, device="cuda:0", budget_bytes=budget)
    assert result.device == "cuda:0"
    np.testing.assert_allclose(result.output, left @ right, rtol=1e-12, atol=1e-12)


def test_gpu_d2h_overlap_synchronizes_before_next_zero(monkeypatch):
    log = []

    class RecordingTensor(FakeTensor):
        def __getitem__(self, key):
            return RecordingTensor(self.array[key])

        def copy_(self, source, *, non_blocking=False):
            log.append("d2h" if non_blocking else "load")
            super().copy_(source, non_blocking=non_blocking)

        def zero_(self):
            log.append("zero_")
            super().zero_()

    class RecordingEvent:
        def record(self):
            log.append("event.record")

        def synchronize(self):
            log.append("event.synchronize")

    _install_fake_torch(monkeypatch, tensor=RecordingTensor, event=RecordingEvent)
    rng = np.random.default_rng(8)
    left = rng.normal(size=(9, 22))[:, ::2]
    right = rng.normal(size=(11, 28))[:, ::2]
    result = matmul(left, right, device="cuda:0", budget_bytes=256)
    np.testing.assert_allclose(result.output, left @ right, rtol=1e-12, atol=1e-12)
    assert log.count("d2h") > 1
    for index, operation in enumerate(log):
        if operation == "d2h":
            assert log[index + 1] == "event.record"
    records = [
        index for index, operation in enumerate(log) if operation == "event.record"
    ]
    # Between blocks: the next load is issued, then the event is waited
    # on, and only then is the result tile zeroed.
    for record_index in records[:-1]:
        sync_index = log.index("event.synchronize", record_index)
        assert "load" in log[record_index + 1 : sync_index]
        assert log.index("zero_", record_index) > sync_index
    assert log[-1] == "event.synchronize"
