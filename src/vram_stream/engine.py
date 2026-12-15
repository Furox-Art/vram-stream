"""Run a matrix product without placing the full matrices on a GPU."""

from __future__ import annotations

import importlib
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .cuda_workspace import FREE_VRAM_SHARE_DENOMINATOR, FREE_VRAM_SHARE_NUMERATOR
from .planner import DEFAULT_BUDGET_BYTES, TilePlan, matrix_dtype, plan_matmul


class DeviceUnavailableError(RuntimeError):
    """The requested GPU backend or device is unavailable."""


@dataclass(frozen=True, slots=True)
class MatmulResult:
    """The host result and the tile plan used to compute it."""

    output: np.ndarray
    plan: TilePlan
    device: str
    elapsed_seconds: float
    oom_retries: int


def _cuda_device(device: str):
    if not isinstance(device, str) or not re.fullmatch(
        r"auto|cpu|cuda(?::[0-9]+)?", device
    ):
        raise ValueError("device must be auto, cpu, cuda or cuda:<index>")
    if device == "cpu":
        return None
    try:
        torch = importlib.import_module("torch")
    except (ImportError, OSError, RuntimeError) as error:
        if device == "auto":
            return None
        raise DeviceUnavailableError(
            "Install a GPU-enabled build of PyTorch."
        ) from error
    try:
        available = torch.cuda.is_available()
    except RuntimeError as error:
        if device == "auto":
            return None
        raise DeviceUnavailableError(
            "PyTorch could not probe for a CUDA or ROCm device."
        ) from error
    if not available:
        if device == "auto":
            return None
        raise DeviceUnavailableError("PyTorch could not find a CUDA or ROCm device.")
    if ":" in device:
        index_text = device.split(":", 1)[1]
        # Bound the digit count before int(): Python refuses excessively
        # long integer literals with its own unhelpful ValueError.
        if len(index_text) > 10:
            raise DeviceUnavailableError("GPU index is unavailable.")
        index = int(index_text)
    else:
        index = torch.cuda.current_device()
    if index >= torch.cuda.device_count():
        raise DeviceUnavailableError(f"GPU index {index} is unavailable.")
    return torch, index


def _mapped_path(array: np.ndarray) -> Path | None:
    current: object = array
    while isinstance(current, np.ndarray):
        if isinstance(current, np.memmap) and current.filename is not None:
            return Path(current.filename).resolve()
        current = current.base
    return None


def _check_output(
    out: np.ndarray, left: np.ndarray, right: np.ndarray, plan: TilePlan
) -> None:
    if not isinstance(out, np.ndarray):
        raise TypeError("out must be a NumPy array")
    if out.shape != plan.output_shape or out.dtype != left.dtype:
        raise ValueError("out must match the result shape and dtype")
    if not out.flags.writeable or not (
        out.flags.c_contiguous or out.flags.f_contiguous
    ):
        raise ValueError("out must be writable and contiguous")
    mapped = _mapped_path(out)
    for source in (left, right):
        if np.may_share_memory(out, source):
            raise ValueError("out must not share memory with either input")
        if mapped is not None:
            path = _mapped_path(source)
            if path is not None:
                try:
                    same_file = mapped == path or mapped.samefile(path)
                except OSError:
                    same_file = mapped == path
                if same_file:
                    raise ValueError("out must not map a file used as input")


def _blocks(length: int, width: int):
    for start in range(0, length, width):
        yield slice(start, min(start + width, length))


def _numpy_matmul(
    left: np.ndarray, right: np.ndarray, out: np.ndarray, plan: TilePlan
) -> None:
    if left.shape[1] == 0:
        out.fill(0)
        return
    inner_blocks = list(_blocks(left.shape[1], plan.tile_inner))
    # The first inner product writes straight into the destination tile;
    # later blocks accumulate through a scratch buffer. This avoids a
    # fill(0) pass over every output tile and the scratch allocation
    # whenever the inner dimension fits in a single block.
    buffer = (
        None
        if len(inner_blocks) <= 1
        else np.empty((plan.tile_rows, plan.tile_columns), dtype=left.dtype)
    )
    for rows in _blocks(out.shape[0], plan.tile_rows):
        for columns in _blocks(out.shape[1], plan.tile_columns):
            dest = out[rows, columns]
            first = True
            for inner in inner_blocks:
                if first:
                    np.matmul(left[rows, inner], right[inner, columns], out=dest)
                    first = False
                else:
                    assert buffer is not None
                    product = buffer[: dest.shape[0], : dest.shape[1]]
                    np.matmul(left[rows, inner], right[inner, columns], out=product)
                    np.add(dest, product, out=dest)


def _torch_matmul(
    torch, device, left, right, out, plan: TilePlan,
    *, pipelined: bool = False, budget_bytes: int | None = None,
) -> None:
    shapes = (
        (plan.tile_rows, plan.tile_inner),
        (plan.tile_inner, plan.tile_columns),
        (plan.tile_rows, plan.tile_columns),
    )

    # Staging buffers accept strided or read-only input arrays. Prefer
    # page-locked (pinned) host memory: DMA copies then avoid the driver
    # bounce-buffer staging pageable memory needs. Fall back to pageable NumPy
    # buffers when pinning is unavailable for any reason.
    def _host_buffer(shape):
        try:
            return torch.empty(shape, dtype=left.dtype, pin_memory=True)
        except (RuntimeError, TypeError, AttributeError):
            return torch.from_numpy(np.empty(shape, dtype=left.dtype))

    itemsize = left.dtype.itemsize
    slot_bytes = (plan.tile_rows * plan.tile_inner + plan.tile_inner * plan.tile_columns) * itemsize
    use_pipeline = pipelined and plan.tile_bytes + slot_bytes <= (
        budget_bytes if budget_bytes is not None else plan.budget_bytes
    )
    load_stream = compute_stream = None
    loaded_events: list = []
    if use_pipeline:
        try:
            load_stream = torch.cuda.Stream(device=device)
            compute_stream = torch.cuda.Stream(device=device)
            loaded_events = [torch.cuda.Event() for _ in range(2)]
        except (RuntimeError, TypeError, AttributeError):
            load_stream = compute_stream = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if load_stream is None:
            _torch_matmul_sequential(
                torch, device, left, right, out, plan, shapes, _host_buffer
            )
            return
        _torch_matmul_pipelined(
            torch,
            device,
            left,
            right,
            out,
            plan,
            shapes,
            _host_buffer,
            load_stream,
            compute_stream,
            loaded_events,
        )


def _torch_matmul_sequential(torch, device, left, right, out, plan, shapes, _host_buffer) -> None:
    cpu_left, cpu_right, cpu_result = (_host_buffer(shape) for shape in shapes)
    host_left, host_right, host_result = (
        tensor.numpy() for tensor in (cpu_left, cpu_right, cpu_result)
    )
    gpu_left, gpu_right, gpu_result = (
        torch.empty(shape, device=device, dtype=cpu_left.dtype) for shape in shapes
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for rows in _blocks(out.shape[0], plan.tile_rows):
            for columns in _blocks(out.shape[1], plan.tile_columns):
                row_count = rows.stop - rows.start
                column_count = columns.stop - columns.start
                result_tile = gpu_result[:row_count, :column_count]
                result_tile.zero_()
                for inner in _blocks(left.shape[1], plan.tile_inner):
                    inner_count = inner.stop - inner.start
                    a = (slice(row_count), slice(inner_count))
                    b = (slice(inner_count), slice(column_count))
                    a_tile = left[rows, inner]
                    if a_tile.flags.c_contiguous:
                        # Zero-copy host view: the H2D copy below reads the
                        # caller's buffer directly, skipping the RAM->RAM
                        # staging copy. Read-only inputs warn in from_numpy.
                        gpu_left[a].copy_(torch.from_numpy(a_tile))
                    else:
                        np.copyto(host_left[a], a_tile)
                        gpu_left[a].copy_(cpu_left[a])
                    b_tile = right[inner, columns]
                    if b_tile.flags.c_contiguous:
                        gpu_right[b].copy_(torch.from_numpy(b_tile))
                    else:
                        np.copyto(host_right[b], b_tile)
                        gpu_right[b].copy_(cpu_right[b])
                    result_tile.addmm_(gpu_left[a], gpu_right[b])
                result = (slice(row_count), slice(column_count))
                cpu_result[result].copy_(result_tile)
                np.copyto(out[rows, columns], host_result[result])


def _torch_matmul_pipelined(
    torch, device, left, right, out, plan, shapes, _host_buffer,
    load_stream, compute_stream, loaded_events,
) -> None:
    """Double-buffered pipeline: H2D of the next inner tile overlaps the
    addmm of the current one on separate streams. Host staging slots are
    guarded by their load events so a slot is never overwritten while its
    DMA copy is still reading it."""
    cpu_lefts = [_host_buffer(shapes[0]) for _ in range(2)]
    cpu_rights = [_host_buffer(shapes[1]) for _ in range(2)]
    cpu_result = _host_buffer(shapes[2])
    host_lefts = [tensor.numpy() for tensor in cpu_lefts]
    host_rights = [tensor.numpy() for tensor in cpu_rights]
    host_result = cpu_result.numpy()
    gpu_lefts = [
        torch.empty(shapes[0], device=device, dtype=cpu_lefts[0].dtype)
        for _ in range(2)
    ]
    gpu_rights = [
        torch.empty(shapes[1], device=device, dtype=cpu_rights[0].dtype)
        for _ in range(2)
    ]
    gpu_result = torch.empty(shapes[2], device=device, dtype=cpu_lefts[0].dtype)
    done_event = torch.cuda.Event()
    slot_used = [False, False]

    def load_tile(slot: int, rows, columns, inner) -> None:
        row_count = rows.stop - rows.start
        column_count = columns.stop - columns.start
        inner_count = inner.stop - inner.start
        a = (slice(row_count), slice(inner_count))
        b = (slice(inner_count), slice(column_count))
        if slot_used[slot]:
            loaded_events[slot].synchronize()
        with torch.cuda.stream(load_stream):
            a_tile = left[rows, inner]
            if a_tile.flags.c_contiguous:
                gpu_lefts[slot][a].copy_(
                    torch.from_numpy(a_tile), non_blocking=True
                )
            else:
                np.copyto(host_lefts[slot][a], a_tile)
                gpu_lefts[slot][a].copy_(cpu_lefts[slot][a], non_blocking=True)
            b_tile = right[inner, columns]
            if b_tile.flags.c_contiguous:
                gpu_rights[slot][b].copy_(
                    torch.from_numpy(b_tile), non_blocking=True
                )
            else:
                np.copyto(host_rights[slot][b], b_tile)
                gpu_rights[slot][b].copy_(cpu_rights[slot][b], non_blocking=True)
        loaded_events[slot].record(load_stream)
        slot_used[slot] = True

    for rows in _blocks(out.shape[0], plan.tile_rows):
        for columns in _blocks(out.shape[1], plan.tile_columns):
            row_count = rows.stop - rows.start
            column_count = columns.stop - columns.start
            result_tile = gpu_result[:row_count, :column_count]
            with torch.cuda.stream(compute_stream):
                result_tile.zero_()
            inners = list(_blocks(left.shape[1], plan.tile_inner))
            load_tile(0, rows, columns, inners[0])
            for index, inner in enumerate(inners):
                slot = index % 2
                if index + 1 < len(inners):
                    load_tile(1 - slot, rows, columns, inners[index + 1])
                inner_count = inner.stop - inner.start
                a = (slice(row_count), slice(inner_count))
                b = (slice(inner_count), slice(column_count))
                compute_stream.wait_event(loaded_events[slot])
                with torch.cuda.stream(compute_stream):
                    result_tile.addmm_(gpu_lefts[slot][a], gpu_rights[slot][b])
            result = (slice(row_count), slice(column_count))
            with torch.cuda.stream(compute_stream):
                cpu_result[result].copy_(result_tile, non_blocking=True)
            done_event.record(compute_stream)
            done_event.synchronize()
            np.copyto(out[rows, columns], host_result[result])


def _cuda_matmul(
    torch, index, left, right, out, plan: TilePlan
) -> tuple[TilePlan, int]:
    minimum = 3 * left.dtype.itemsize
    with torch.cuda.device(index), torch.inference_mode():
        free, _ = torch.cuda.mem_get_info(index)
        budget = min(
            plan.budget_bytes,
            free * FREE_VRAM_SHARE_NUMERATOR // FREE_VRAM_SHARE_DENOMINATOR,
        )
        if budget < minimum:
            raise RuntimeError(
                f"GPU {index} has insufficient free memory for three values."
            )
        device = torch.device("cuda", index)
        # The double-buffered pipeline needs a second set of staging
        # buffers, so plan tiles against half the budget when streams
        # are available (two staging sets plus the result buffer then
        # fit the full budget).
        try:
            torch.cuda.Stream(device=device)
            torch.cuda.Stream(device=device)
            pipelined = True
        except (RuntimeError, TypeError, AttributeError):
            pipelined = False
        retries = 0
        while True:
            planning_budget = max(minimum, budget // 2) if pipelined else budget
            plan = plan_matmul(
                left.shape, right.shape, dtype=left.dtype, budget_bytes=planning_budget
            )
            try:
                _torch_matmul(
                    torch, device, left, right, out, plan,
                    pipelined=pipelined, budget_bytes=budget,
                )
            except torch.cuda.OutOfMemoryError:
                if plan.tile_bytes == minimum:
                    raise
            else:
                return plan, retries
            # The failed call's tensor references are released before retrying.
            # Every output block, including any already written, is recomputed.
            torch.cuda.empty_cache()
            budget = max(minimum, plan.tile_bytes // 2)
            retries += 1


def matmul(
    left: np.ndarray,
    right: np.ndarray,
    *,
    out: np.ndarray | None = None,
    device: str = "auto",
    budget_bytes: int = DEFAULT_BUDGET_BYTES,
) -> MatmulResult:
    """Multiply two host arrays using CPU or GPU tiles.

    Inputs must be two-dimensional NumPy arrays with the same float32 or
    float64 dtype. A supplied output must be independent of both inputs.
    The byte budget covers the three planned GPU data buffers.
    """
    if not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray):
        raise TypeError("left and right must be NumPy arrays")
    if matrix_dtype(left.dtype) != matrix_dtype(right.dtype):
        raise ValueError("left and right must have the same dtype")
    plan = plan_matmul(
        left.shape, right.shape, dtype=left.dtype, budget_bytes=budget_bytes
    )
    if out is not None:
        _check_output(out, left, right, plan)
    gpu = _cuda_device(device)
    result = np.empty(plan.output_shape, dtype=left.dtype) if out is None else out
    start = perf_counter()
    retries = 0
    used_device = "cpu"
    if plan.tile_bytes == 0:
        result.fill(0)
    elif gpu is None:
        _numpy_matmul(left, right, result, plan)
    else:
        torch, index = gpu
        plan, retries = _cuda_matmul(torch, index, left, right, result, plan)
        used_device = f"cuda:{index}"
    return MatmulResult(result, plan, used_device, perf_counter() - start, retries)
