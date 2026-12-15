"""Plan the three device buffers used by a blocked matrix product."""

from collections.abc import Sequence
from dataclasses import dataclass
from operator import index

import numpy as np
from numpy.typing import DTypeLike

MIB = 1 << 20
DEFAULT_BUDGET_BYTES = 256 * MIB


def matrix_dtype(dtype: DTypeLike) -> np.dtype:
    result = np.dtype(dtype)
    if result not in (np.dtype("float16"), np.dtype("float32"), np.dtype("float64")):
        raise ValueError("matrices must use native-endian float16, float32 or float64")
    return result


def result_itemsize(dtype: DTypeLike) -> int:
    """Element size of the accumulation buffer for a matrix dtype.

    float16 inputs accumulate in float32 (tensor-core friendly, and the
    fp16 result would overflow the accumulation range); other dtypes
    accumulate in their own precision.
    """
    return 4 if np.dtype(dtype) == np.dtype("float16") else np.dtype(dtype).itemsize


def _integer(value: int, label: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{label} must be an integer")
    try:
        number = index(value)
    except (TypeError, OverflowError) as error:
        raise TypeError(f"{label} must be an integer") from error
    if number < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return number


def _shape(value: Sequence[int], name: str) -> tuple[int, int]:
    if len(value) != 2:
        raise ValueError(f"{name} must be two-dimensional")
    return _integer(value[0], f"{name} rows", 0), _integer(
        value[1], f"{name} columns", 0
    )


@dataclass(frozen=True, slots=True)
class TilePlan:
    """Matrix shapes, tile shapes and the byte count of the three data buffers."""

    left_shape: tuple[int, int]
    right_shape: tuple[int, int]
    dtype: str
    tile_rows: int
    tile_columns: int
    tile_inner: int
    tile_bytes: int
    budget_bytes: int
    full_matrix_bytes: int

    @property
    def output_shape(self) -> tuple[int, int]:
        return self.left_shape[0], self.right_shape[1]


def plan_matmul(
    left_shape: Sequence[int],
    right_shape: Sequence[int],
    *,
    dtype: DTypeLike = "float32",
    budget_bytes: int = DEFAULT_BUDGET_BYTES,
) -> TilePlan:
    """Find a traffic-minimal tile within a byte budget, without allocating arrays.

    Starts from the largest balanced (cube-edge) tile, then hill-climbs
    deterministic threshold neighbours: growing a dimension to the next
    value that drops its block count, shrinking it to the smallest value
    with the same block count, or shrinking the inner tile. A move is
    kept only when its (traffic, size) score is strictly lower, so the
    search terminates at a local optimum whose traffic is no worse than
    the cube-edge tile's. Traffic in elements read plus written is
    ``M*K*ceil(N/c) + K*N*ceil(M/r) + M*N``; it does not depend on the
    inner tile, so that dimension is finally grown back to the largest
    value the budget allows.
    """
    rows, inner = _shape(left_shape, "left matrix")
    right_inner, columns = _shape(right_shape, "right matrix")
    if inner != right_inner:
        raise ValueError(f"matrix inner dimensions differ ({inner} and {right_inner})")
    scalar = matrix_dtype(dtype)
    budget = _integer(budget_bytes, "budget_bytes", 1)

    def size(r: int, c: int, k: int) -> int:
        return (r * k + k * c) * scalar.itemsize + r * c * result_itemsize(scalar)

    full = size(rows, columns, inner)
    if min(rows, columns, inner) == 0:
        tile_rows = tile_columns = tile_inner = tile_bytes = 0
    else:
        minimum = size(1, 1, 1)
        if budget < minimum:
            raise ValueError(f"budget_bytes must be at least {minimum} for this dtype")
        low, high = 1, max(rows, columns, inner)
        while low < high:
            edge = (low + high + 1) // 2
            required = size(min(rows, edge), min(columns, edge), min(inner, edge))
            if required <= budget:
                low = edge
            else:
                high = edge - 1
        tile_rows = min(rows, low)
        tile_columns = min(columns, low)
        tile_inner = min(inner, low)
        tile_bytes = size(tile_rows, tile_columns, tile_inner)

        def traffic(r: int, c: int) -> int:
            return (
                rows * inner * (-(-columns // c))
                + inner * columns * (-(-rows // r))
                + rows * columns
            )

        best_tile = (tile_rows, tile_columns, tile_inner)
        best_score = (traffic(tile_rows, tile_columns), tile_bytes)
        improved = True
        while improved:
            improved = False
            cur_rows, cur_columns, cur_inner = best_tile
            neighbors: list[tuple[int, int, int]] = []
            if cur_rows < rows:
                blocks = -(-rows // cur_rows)
                grown_rows = -(-rows // max(1, blocks - 1))
                neighbors.append((grown_rows, cur_columns, cur_inner))
            shrunk_rows = -(-rows // (-(-rows // cur_rows)))
            if shrunk_rows < cur_rows:
                neighbors.append((shrunk_rows, cur_columns, cur_inner))
            if cur_columns < columns:
                blocks = -(-columns // cur_columns)
                grown_columns = -(-columns // max(1, blocks - 1))
                neighbors.append((cur_rows, grown_columns, cur_inner))
            shrunk_columns = -(-columns // (-(-columns // cur_columns)))
            if shrunk_columns < cur_columns:
                neighbors.append((cur_rows, shrunk_columns, cur_inner))
            if cur_inner > 1:
                neighbors.append((cur_rows, cur_columns, 1))
            for next_rows, next_columns, next_inner in neighbors:
                next_size = size(next_rows, next_columns, next_inner)
                if next_size <= budget:
                    next_score = (traffic(next_rows, next_columns), next_size)
                    if next_score < best_score:
                        best_tile = (next_rows, next_columns, next_inner)
                        best_score = next_score
                        improved = True
        tile_rows, tile_columns, tile_inner = best_tile
        tile_inner = min(
            inner,
            (budget - tile_rows * tile_columns * result_itemsize(scalar))
            // ((tile_rows + tile_columns) * scalar.itemsize),
        )
        tile_bytes = size(tile_rows, tile_columns, tile_inner)
    return TilePlan(
        (rows, inner),
        (inner, columns),
        scalar.name,
        tile_rows,
        tile_columns,
        tile_inner,
        tile_bytes,
        budget,
        full,
    )
