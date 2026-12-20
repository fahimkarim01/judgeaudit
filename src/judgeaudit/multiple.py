"""Auditing several judges on one task, with a correction for testing many at once."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Mapping, Sequence

import numpy as np

from .altra import AltraResult, altra_test


def adjust_pvalues(p: Sequence[float], method: str = "holm") -> np.ndarray:
    """Multiplicity-adjusted p-values.

    ``holm`` controls the family-wise error rate, ``bh`` the false discovery
    rate (Benjamini-Hochberg).
    """
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    if method == "holm":
        adj = np.maximum.accumulate((m - np.arange(m)) * ranked)
    elif method == "bh":
        adj = np.minimum.accumulate((m / (np.arange(m) + 1) * ranked)[::-1])[::-1]
    else:
        raise ValueError("method must be 'holm' or 'bh'")
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


@dataclass
class JudgeVerdict:
    name: str
    result: AltraResult
    p_adjusted: float
    passed_adjusted: bool

    @property
    def passed_raw(self) -> bool:
        return self.result.passed


def audit_judges(
    human: Sequence[Sequence[Hashable]],
    judges: Mapping[str, Sequence[Hashable]],
    *,
    adjust: str = "holm",
    alpha: float = 0.05,
    B: int = 300,
    B_refine: int = 5000,
    refine_below: float = 0.1,
    seed: int = 0,
    **test_kwargs,
) -> list[JudgeVerdict]:
    """Test every judge, then correct for the number of judges tested.

    A bootstrap p-value cannot be smaller than ``1 / (B + 1)``, which is too
    coarse for a multiplicity correction over many judges. So every judge is
    first tested with ``B`` draws, and those with ``p < refine_below`` are
    repeated with ``B_refine`` draws. The correction is applied over all
    judges.
    """
    first = {name: altra_test(human, lab, B=B, alpha=alpha, seed=seed, **test_kwargs)
             for name, lab in judges.items()}
    final = {}
    for name, res in first.items():
        if res.p_value < refine_below:
            final[name] = altra_test(human, judges[name], B=B_refine, alpha=alpha, seed=seed, **test_kwargs)
        else:
            final[name] = res
    names = list(final)
    p_adj = adjust_pvalues([final[n].p_value for n in names], adjust)
    return [JudgeVerdict(n, final[n], float(pa), bool(pa < alpha)) for n, pa in zip(names, p_adj)]
