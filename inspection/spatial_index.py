"""Rtree spatial indexing and SciPy geometric matching utilities.

Provides:
- ``SpatialRectIndex``: fast 2D/3D bounding-box spatial index backed by ``rtree``
  (falls back gracefully to linear scan if ``rtree`` is unavailable).
- ``optimal_assign_cost_matrix``: globally optimal bipartite assignment using
  ``scipy.optimize.linear_sum_assignment`` (Hungarian algorithm).
- ``chamfer_surface_distance``: symmetric Chamfer and Hausdorff point-cloud
  distances using ``scipy.spatial.cKDTree``.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np


def _rect_xyxy(rect: Sequence[float]) -> tuple[float, float, float, float]:
    """Convert `[x, y, w, h]` rectangle into `(xmin, ymin, xmax, ymax)`."""
    x, y, w, h = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    return (min(x, x + w), min(y, y + h), max(x, x + w), max(y, y + h))


class SpatialRectIndex:
    """Fast spatial bounding-box index backed by ``rtree.index.Index``.

    Stores items keyed by integer index `0..N-1` with `[x, y, w, h]` rects.
    """

    def __init__(self, items: Sequence[tuple[Any, Sequence[float]]] = ()) -> None:
        self._items: list[Any] = []
        self._rects: list[tuple[float, float, float, float]] = []
        self._idx: Any = None
        try:
            from rtree import index as rtree_index  # type: ignore

            self._idx = rtree_index.Index()
            self.backend = "rtree"
        except Exception:
            self._idx = None
            self.backend = "fallback"

        for payload, rect in items:
            self.insert(payload, rect)

    def __len__(self) -> int:
        return len(self._items)

    def insert(self, payload: Any, rect: Sequence[float]) -> int:
        bounds = _rect_xyxy(rect)
        item_id = len(self._items)
        self._items.append(payload)
        self._rects.append(bounds)
        if self._idx is not None:
            self._idx.insert(item_id, bounds)
        return item_id

    @staticmethod
    def _bounds_gap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        dx = max(0.0, max(b[0] - a[2], a[0] - b[2]))
        dy = max(0.0, max(b[1] - a[3], a[1] - b[3]))
        return float(math.hypot(dx, dy))

    def query_overlapping(self, rect: Sequence[float]) -> list[tuple[int, Any]]:
        """Return `(id, payload)` entries whose bounding box intersects `rect`."""
        q = _rect_xyxy(rect)
        if self._idx is not None:
            ids = list(self._idx.intersection(q))
        else:
            ids = [
                i
                for i, b in enumerate(self._rects)
                if not (b[2] < q[0] or q[2] < b[0] or b[3] < q[1] or q[3] < b[1])
            ]
        return [(i, self._items[i]) for i in ids]

    def query_within_distance(
        self,
        rect: Sequence[float],
        max_distance: float,
    ) -> list[tuple[float, int, Any]]:
        """Return `(gap_distance, id, payload)` sorted nearest-first within `max_distance`."""
        pad = max(0.0, float(max_distance))
        q = _rect_xyxy(rect)
        expanded = (q[0] - pad, q[1] - pad, q[2] + pad, q[3] + pad)
        if self._idx is not None:
            cand_ids = list(self._idx.intersection(expanded))
        else:
            cand_ids = list(range(len(self._items)))

        hits: list[tuple[float, int, Any]] = []
        for i in cand_ids:
            gap = self._bounds_gap(q, self._rects[i])
            if gap <= pad:
                hits.append((gap, i, self._items[i]))
        hits.sort(key=lambda item: (item[0], item[1]))
        return hits

    def nearest_k(self, rect: Sequence[float], k: int = 5) -> list[tuple[float, int, Any]]:
        """Return up to `k` nearest `(gap_distance, id, payload)` items to `rect`."""
        if k <= 0 or not self._items:
            return []
        q = _rect_xyxy(rect)
        if self._idx is not None:
            # Request a small margin beyond k because rtree ranks by box distance ties
            cand_ids = list(self._idx.nearest(q, min(len(self._items), max(k, k + 4))))
        else:
            cand_ids = list(range(len(self._items)))
        ranked = [(self._bounds_gap(q, self._rects[i]), i, self._items[i]) for i in cand_ids]
        ranked.sort(key=lambda item: (item[0], item[1]))
        return ranked[:k]


def optimal_assign_cost_matrix(
    cost_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    max_cost: float | None = None,
) -> list[tuple[int, int, float]]:
    """Solve minimum-cost bipartite matching using ``scipy.optimize.linear_sum_assignment``.

    Returns `(row_idx, col_idx, cost)` pairs filtered by `cost <= max_cost`
    (when `max_cost` is provided). Uses an unmatchable sentinel padding when
    necessary so partial matches stay globally optimal.
    """
    from scipy.optimize import linear_sum_assignment  # type: ignore

    arr = np.asarray(cost_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return []

    n_rows, n_cols = arr.shape
    big = float(max(1e9, (np.nanmax(arr[np.isfinite(arr)]) if np.any(np.isfinite(arr)) else 1.0) * 1000.0))
    if max_cost is not None:
        cutoff = float(max_cost)
        # Replace disallowed pairs with a huge penalty and add dummy columns so rows can skip cleanly
        sanitized = np.where(np.isfinite(arr) & (arr <= cutoff), arr, big)
        padded = np.full((n_rows, n_cols + n_rows), cutoff + 1.0, dtype=np.float64)
        padded[:, :n_cols] = sanitized
        r_ind, c_ind = linear_sum_assignment(padded)
        matches: list[tuple[int, int, float]] = []
        for r, c in zip(r_ind, c_ind):
            if c < n_cols:
                val = float(arr[r, c])
                if math.isfinite(val) and val <= cutoff:
                    matches.append((int(r), int(c), val))
        return matches

    sanitized = np.where(np.isfinite(arr), arr, big)
    r_ind, c_ind = linear_sum_assignment(sanitized)
    return [
        (int(r), int(c), float(arr[r, c]))
        for r, c in zip(r_ind, c_ind)
        if math.isfinite(float(arr[r, c]))
    ]


def chamfer_surface_distance(
    points_a: Sequence[Sequence[float]] | np.ndarray,
    points_b: Sequence[Sequence[float]] | np.ndarray,
) -> dict[str, float]:
    """Compute symmetric Chamfer mean distance and Hausdorff max distance via ``scipy.spatial.cKDTree``."""
    from scipy.spatial import cKDTree  # type: ignore

    a = np.asarray(points_a, dtype=np.float64)
    b = np.asarray(points_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or len(a) == 0 or len(b) == 0 or a.shape[1] != b.shape[1]:
        return {
            "chamfer_mean": float("inf"),
            "hausdorff_max": float("inf"),
            "mean_a_to_b": float("inf"),
            "mean_b_to_a": float("inf"),
        }

    tree_a = cKDTree(a)
    tree_b = cKDTree(b)
    d_ab, _ = tree_b.query(a)
    d_ba, _ = tree_a.query(b)
    mean_ab = float(np.mean(d_ab))
    mean_ba = float(np.mean(d_ba))
    return {
        "chamfer_mean": 0.5 * (mean_ab + mean_ba),
        "hausdorff_max": float(max(np.max(d_ab), np.max(d_ba))),
        "mean_a_to_b": mean_ab,
        "mean_b_to_a": mean_ba,
    }


__all__ = [
    "SpatialRectIndex",
    "chamfer_surface_distance",
    "optimal_assign_cost_matrix",
]
