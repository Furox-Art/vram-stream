"""Run a matrix product without placing the full matrices on a GPU."""

from __future__ import annotations

import importlib
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .cuda_workspace import FREE_VRAM_SHARE_DENOMINATOR, FREE_VRAM_SHARE_NUMERATOR
from .planner import DEFAULT_BUDGET_BYTES, TilePlan, matrix_dtype, plan_matmul, result_itemsize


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


def _torch_matmul(torch, device, left, right, out, plan: TilePlan) -> None:
    shapes = (
        (plan.tile_rows, plan.tile_inner),
        (plan.tile_inner, plan.tile_columns),
        (plan.tile_rows, plan.tile_columns),
    )

    # Staging buffers accept strided or read-only input arrays. Prefer
    # page-locked (pinned) host memory: DMA copies then avoid the driver
    # bounce-buffer staging pageable memory needs. H2D copies stay
    # synchronous on purpose: the staging buffers are reused every inner
    # tile, and an async (non_blocking) H2D read of a pinned buffer would
    # race the next CPU-side copyto that overwrites it. Fall back to
    # pageable NumPy buffers when pinning is unavailable for any reason.
    def _host_buffer(shape, dtype=None):
        buffer_dtype = left.dtype if dtype is None else dtype
        try:
            return torch.empty(shape, dtype=buffer_dtype, pin_memory=True)
        except (RuntimeError, TypeError, AttributeError):
            return torch.from_numpy(np.empty(shape, dtype=buffer_dtype))

    # float16 inputs accumulate in float32 so tensor-core tiles stay
    # accurate; the fp32 result is cast back to the input dtype on copy-out.
    accumulate_fp32 = left.dtype == np.dtype("float16")
    result_dtype = np.dtype("float32") if accumulate_fp32 else left.dtype
    cpu_left, cpu_right = (_host_buffer(shape) for shape in shapes[:2])
    cpu_result = _host_buffer(shapes[2], result_dtype)
    host_left, host_right, host_result = (
        tensor.numpy() for tensor in (cpu_left, cpu_right, cpu_result)
    )
    gpu_left, gpu_right = (
        torch.empty(shape, device=device, dtype=cpu_left.dtype) for shape in shapes[:2]
    )
    gpu_result = torch.empty(
        shapes[2], device=device, dtype=cpu_result.dtype
    )
    event = torch.cuda.Event()
    # The two strided staging copies write distinct buffers, so they run
    # on two workers; contiguous tiles skip staging (zero-copy below).
    staging_executor = ThreadPoolExecutor(max_workers=2)

    def _load(rows, columns, inner, a, b):
        a_tile = left[rows, inner]
        b_tile = right[inner, columns]
        a_strided = not a_tile.flags.c_contiguous
        b_strided = not b_tile.flags.c_contiguous
        if a_strided and b_strided:
            left_future = staging_executor.submit(np.copyto, host_left[a], a_tile)
            right_future = staging_executor.submit(np.copyto, host_right[b], b_tile)
            left_future.result()
            right_future.result()
        elif a_strided:
            np.copyto(host_left[a], a_tile)
        elif b_strided:
            np.copyto(host_right[b], b_tile)
        # Zero-copy host view for contiguous tiles: the H2D copy reads the
        # caller's buffer directly, skipping the RAM->RAM staging copy.
        # Read-only inputs warn in from_numpy.
        if a_strided:
            gpu_left[a].copy_(cpu_left[a])
        else:
            gpu_left[a].copy_(torch.from_numpy(a_tile))
        if b_strided:
            gpu_right[b].copy_(cpu_right[b])
        else:
            gpu_right[b].copy_(torch.from_numpy(b_tile))

    # The single result buffer is reused every block: the previous
    # block's async D2H must be complete (event) before zero_ touches
    # gpu_result and before its host tile is copied out. The next
    # block's first H2D load uses different buffers, so it is issued
    # before that synchronize; its host copy-out is deferred to the end
    # of the following block, before that block's D2H overwrites
    # cpu_result, overlapping the copy with the following block's tiles.
    pending: tuple[slice, slice, tuple[slice, slice]] = (
        slice(0, 0),
        slice(0, 0),
        (slice(0, 0), slice(0, 0)),
    )
    has_pending = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for rows in _blocks(out.shape[0], plan.tile_rows):
                for columns in _blocks(out.shape[1], plan.tile_columns):
                    row_count = rows.stop - rows.start
                    column_count = columns.stop - columns.start
                    result_tile = gpu_result[:row_count, :column_count]
                    result = (slice(row_count), slice(column_count))
                    inner_blocks = list(_blocks(left.shape[1], plan.tile_inner))
                    for inner in inner_blocks[:1]:
                        preload_count = inner.stop - inner.start
                        _load(
                            rows,
                            columns,
                            inner,
                            (slice(row_count), slice(preload_count)),
                            (slice(preload_count), slice(column_count)),
                        )
                    if has_pending:
                        event.synchronize()
                    result_tile.zero_()
                    for position, inner in enumerate(inner_blocks):
                        inner_count = inner.stop - inner.start
                        a = (slice(row_count), slice(inner_count))
                        b = (slice(inner_count), slice(column_count))
                        if position:
                            _load(rows, columns, inner, a, b)
                        if accumulate_fp32:
                            result_tile.add_(gpu_left[a] @ gpu_right[b])
                        else:
                            result_tile.addmm_(gpu_left[a], gpu_right[b])
                    if has_pending:
                        pending_rows, pending_columns, pending_result = pending
                        np.copyto(
                            out[pending_rows, pending_columns],
                            host_result[pending_result],
                        )
                    pending = (rows, columns, result)
                    has_pending = True
                    cpu_result[result].copy_(result_tile, non_blocking=True)
                    event.record()
            event.synchronize()
            pending_rows, pending_columns, pending_result = pending
            np.copyto(
                out[pending_rows, pending_columns], host_result[pending_result]
            )
    finally:
        staging_executor.shutdown(wait=True)


def _cuda_matmul(
    torch, index, left, right, out, plan: TilePlan
) -> tuple[TilePlan, int]:
    minimum = 2 * left.dtype.itemsize + result_itemsize(left.dtype)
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
        retries = 0
        while True:
            plan = plan_matmul(
                left.shape, right.shape, dtype=left.dtype, budget_bytes=budget
            )
            try:
                _torch_matmul(torch, device, left, right, out, plan)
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

    Inputs must be two-dimensional NumPy arrays with the same float16,
    float32 or float64 dtype. float16 inputs accumulate in float32 on
    the GPU (tensor-core friendly) and are cast back on copy-out.
    A supplied output must be independent of both inputs.
    The byte budget covers the planned GPU data buffers.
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
