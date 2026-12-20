"""Krippendorff's alpha when every item has exactly k labels (no missing values),
computed for many bootstrap rounds at once."""
from __future__ import annotations

import numpy as np


def disagreement_matrix(n_levels: int, metric: str = "nominal") -> np.ndarray:
    """Nominal: 0 if equal, else 1. Ordinal: squared code distance scaled to [0, 1]."""
    if metric == "nominal":
        return 1.0 - np.eye(n_levels)
    if metric == "ordinal":
        v = np.arange(n_levels, dtype=float)
        d = (v[:, None] - v[None, :]) ** 2
        top = d.max()
        return d / top if top > 0 else d
    raise ValueError(f"unknown metric {metric!r}; use 'nominal' or 'ordinal'")


def krippendorff_alpha(panels: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Alpha for panels shaped (..., n_items, k); nan if all labels are identical."""
    n_items, k = panels.shape[-2:]
    n_levels = delta.shape[0]
    if k < 2:
        raise ValueError("each panel needs at least two labels")

    # n_uc: how many times item u received label c
    counts = (panels[..., None] == np.arange(n_levels)).sum(axis=-2).astype(float)
    totals = counts.sum(axis=-2)                       # n_c, shape (..., L)

    cross = np.einsum("...ul,...um->...lm", counts, counts)
    coincid = (cross - totals[..., :, None] * np.eye(n_levels)) / (k - 1)

    n = n_items * k
    d_obs = (coincid * delta).sum(axis=(-2, -1)) / n
    d_exp = (totals[..., :, None] * totals[..., None, :] * delta).sum(axis=(-2, -1)) / (n * (n - 1))

    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = 1.0 - d_obs / d_exp
    return np.where(d_exp > 0, alpha, np.nan)
