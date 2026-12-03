"""Replay sample size from a stated detection limit (never a hard-coded constant)."""
from __future__ import annotations

import math


def replay_sample_size(phi_min: float, eps: float, beta: float, r_min: int, n_max: int) -> int:
    """Smallest n such that a feature with true divergence >= phi_min is missed with
    probability <= beta (one-sided Hoeffding), and n*phi_min >= r_min.

    Raises if the budget n_max cannot support the claimed phi_min: in that case raise
    phi_min (claim less) or increase the budget.
    """
    if not 0 <= eps < phi_min <= 1:
        raise ValueError("need 0 <= eps < phi_min <= 1")
    n_power = math.ceil(math.log(1 / beta) / (2 * (phi_min - eps) ** 2))
    n_rows = math.ceil(r_min / phi_min)
    n = max(n_power, n_rows)
    if n > n_max:
        raise ValueError(f"need n={n} > budget {n_max}: raise phi_min or the budget")
    return n
