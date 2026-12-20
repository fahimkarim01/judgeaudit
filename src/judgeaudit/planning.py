"""How many items are needed before the verdict can be trusted?"""
from __future__ import annotations

from typing import Hashable, Sequence

import numpy as np

from .altra import altra_test


def stability_curve(
    human: Sequence[Sequence[Hashable]],
    judge: Sequence[Hashable],
    sizes: Sequence[int],
    *,
    reps: int = 40,
    seed: int = 0,
    **test_kwargs,
) -> dict[int, float]:
    """Share of random subsamples of each size on which the judge passes.

    Subsamples are drawn without replacement from the items given. Read the
    curve next to the verdict on the full sample: the smallest size at which
    the pass rate settles on the same side tells you how much annotation was
    enough for this task and judge.
    """
    rng = np.random.default_rng(seed)
    n = len(human)
    out = {}
    for size in sizes:
        if size > n:
            continue
        passes = 0
        for r in range(reps):
            pick = rng.choice(n, size=size, replace=False)
            res = altra_test(
                [human[i] for i in pick], [judge[i] for i in pick],
                seed=int(rng.integers(1 << 31)), **test_kwargs,
            )
            passes += res.passed
        out[int(size)] = passes / reps
    return out


def items_needed(curve: dict[int, float], full_verdict: bool, agreement: float = 0.9) -> int | None:
    """Smallest size whose pass rate agrees with the full-sample verdict.

    "Agrees" means the pass rate is at least ``agreement`` if the full-sample
    verdict is a pass, or at most ``1 - agreement`` if it is a fail. Returns
    ``None`` when no tested size gets there.
    """
    for size in sorted(curve):
        rate = curve[size]
        if (full_verdict and rate >= agreement) or (not full_verdict and rate <= 1 - agreement):
            return size
    return None
