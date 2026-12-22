"""Widths that must add up (5.74 + 21.00 + 5.74 = 32.48).

Changing one of them forces another to follow.  ``Chain.fit`` keeps the sizes the user fixed exactly
and moves as few of the others as possible, each inside its own limits (a small linear programme).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog


class ChainConflict(ValueError):
    """The fixed sizes cannot fit together inside the limits of the others."""

    def __init__(self, linked: list[int]) -> None:
        super().__init__("These sizes do not add up.")
        self.linked = linked


class Chain:
    """``rows`` are (coefficients per level, right-hand side); ``dim_of_row`` names the dimension that
    supplies the right-hand side of a row, the other rows (symmetry, origin) are constants."""

    def __init__(self, n_levels: int, rows: list[tuple[dict[int, float], float]], dim_of_row: dict[int, int]) -> None:
        self.A = np.zeros((len(rows), n_levels))
        for i, (co, _) in enumerate(rows):
            for j, c in co.items():
                self.A[i, j] = c
        self.const = np.array([0.0 if i in dim_of_row else b for i, (_, b) in enumerate(rows)])
        self.row_of = {k: i for i, k in dim_of_row.items()}
        self.dims = list(self.row_of)
        redundant = null_space(self.A.T) if len(rows) else np.zeros((0, 0))
        self._together = np.abs(redundant @ redundant.T) > 1e-9 if redundant.size else np.zeros((len(rows),) * 2, bool)

    def linked(self, k: int) -> list[int]:
        """Dimensions that have to add up together with ``k`` (without ``k``)."""
        if k not in self.row_of:
            return []
        i = self.row_of[k]
        return [m for m in self.dims if m != k and self._together[i, self.row_of[m]]]

    @property
    def closed(self) -> set[int]:
        return {k for k in self.dims if self.linked(k)}

    def _programme(self, base, limits, fixed):
        nz, nv = self.A.shape[1], len(self.dims)
        S = np.zeros((len(self.A), nv))
        for c, k in enumerate(self.dims):
            S[self.row_of[k], c] = 1.0
        eq = np.hstack([self.A, -S, np.zeros((len(self.A), nv))])
        # t >= |v - base|, weighted so that every size moves by a similar share of its tolerance
        eye, zero = np.eye(nv), np.zeros((nv, nz))
        b = np.array([base[k] for k in self.dims])
        ub = np.vstack([np.hstack([zero, eye, -eye]), np.hstack([zero, -eye, -eye])])
        bounds, weight = [(None, None)] * nz, []
        for k in self.dims:
            lo, hi = (fixed[k],) * 2 if k in fixed else limits[k]
            bounds.append((lo, hi))
            width = (hi - lo) if lo is not None and hi is not None else 0.1
            weight.append(1.0 / max(width, 0.01))
        bounds += [(0, None)] * nv
        return eq, ub, np.r_[b, -b], bounds, weight, nz, nv

    def _solve(self, cost, prog):
        eq, ub, ub_rhs, bounds, *_ = prog
        return linprog(cost, A_ub=ub, b_ub=ub_rhs, A_eq=eq, b_eq=self.const, bounds=bounds, method="highs")

    def fit(self, base: dict[int, float], limits: dict[int, tuple], fixed: dict[int, float]) -> dict[int, float]:
        """Sizes for all dimensions of the chain, ``fixed`` kept as they are.  Raises ChainConflict."""
        want = {k: fixed.get(k, base[k]) for k in self.dims}
        if not self.closed or self.adds_up(want):
            return want
        prog = self._programme(base, limits, fixed)
        nz, nv = prog[5], prog[6]
        res = self._solve(np.r_[np.zeros(nz + nv), prog[4]], prog)
        if res.status != 0:
            raise ChainConflict(sorted(self.closed))
        return {k: want[k] if k in fixed else round(float(res.x[nz + c]), 6) for c, k in enumerate(self.dims)}

    def adds_up(self, values: dict[int, float]) -> bool:
        b = self.const.copy()
        for k, i in self.row_of.items():
            b[i] = values[k]
        z, *_ = np.linalg.lstsq(self.A, b, rcond=None)
        return float(np.max(np.abs(self.A @ z - b), initial=0.0)) < 2e-6

    def reach(self, k: int, base, limits, fixed) -> tuple[float, float] | None:
        """Smallest and largest size ``k`` can have while the other fixed sizes stay."""
        prog = self._programme(base, limits, {m: v for m, v in fixed.items() if m != k})
        out = []
        for sign in (1.0, -1.0):
            cost = np.zeros(len(prog[3]))
            cost[prog[5] + self.dims.index(k)] = sign
            res = self._solve(cost, prog)
            if res.status == 3:  # no bound on this side
                out.append(math.inf * -sign)
            elif res.status != 0:
                return None
            else:
                out.append(round(float(res.x[prog[5] + self.dims.index(k)]), 6))
        return out[0], out[1]
