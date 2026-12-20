"""AltRA-Test (Omar et al., 2026, arXiv:2611.26073), built on the Alt-Test of
Calderon et al. (2025, arXiv:2501.10970).

Each bootstrap round resamples the items, draws k human labels per item and
replaces one of them with the judge's label. Agreement of the mixed panels is
compared with agreement of the human-only panels, with a margin that grows when
humans disagree more.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Sequence

import numpy as np

from .agreement import disagreement_matrix, krippendorff_alpha
from .panels import draw_panels, encode

LOW_AGREEMENT = 0.2   # below this, a pass says little about usefulness


@dataclass
class AltraResult:
    passed: bool
    p_value: float
    q_alpha: float                 # lower alpha-quantile of the adjusted difference
    mean_delta: float              # mixed minus human agreement
    mean_delta_adj: float
    agreement_human: float
    agreement_mixed: float
    margin: float
    n_items: int
    n_dropped: int
    alpha: float
    c: float
    k: int
    kc: int
    B: int
    metric: str
    warnings: list = field(default_factory=list)
    delta_adj_draws: np.ndarray | None = field(default=None, repr=False)

    def summary(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        lines = [
            f"{verdict}  (p = {self.p_value:.4f}, lower {self.alpha:.0%} bound = {self.q_alpha:+.4f})",
            f"human agreement {self.agreement_human:.3f}   mixed-panel agreement {self.agreement_mixed:.3f}"
            f"   margin {self.margin:.3f}",
            f"items used {self.n_items} (dropped {self.n_dropped}), bootstrap draws {self.B}",
        ]
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def altra_test(
    human: Sequence[Sequence[Hashable]],
    judge: Sequence[Hashable],
    *,
    levels: Sequence[Hashable] | None = None,
    metric: str = "nominal",
    k: int = 3,
    kc: int = 3,
    c: float = 0.1,
    alpha: float = 0.05,
    B: int = 300,
    seed: int | None = 0,
    keep_draws: bool = False,
) -> AltraResult:
    """Test one judge on one task.

    human: per item, a list of at least k human labels.
    judge: the judge's label per item, None if missing.
    levels: allowed labels in order (needed for ordinal text labels).
    metric: "nominal" or "ordinal".
    k, kc: panel size and the panel size the margin is calibrated for.
    c: largest acceptable relative rise in human disagreement.
    """
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    if k < 3:
        raise ValueError("k must be at least 3")

    enc = encode(human, judge, levels=levels, k=k)
    n = len(enc.counts)
    n_levels = len(enc.levels)
    delta = disagreement_matrix(n_levels, metric)
    rng = np.random.default_rng(seed)

    item_idx = rng.integers(0, n, size=(B, n))
    y_h = draw_panels(rng, enc.labels, enc.counts, item_idx, k)
    y_m = y_h.copy()
    slot = rng.integers(0, k, size=(B, n))
    np.put_along_axis(y_m, slot[..., None], enc.llm[item_idx][..., None].astype(np.int64), axis=-1)

    r_h = krippendorff_alpha(y_h, delta)
    r_m = krippendorff_alpha(y_m, delta)
    ok = np.isfinite(r_h) & np.isfinite(r_m)
    if ok.mean() < 0.95:
        raise ValueError("labels show almost no variation; agreement is undefined")
    r_h, r_m = r_h[ok], r_m[ok]

    diff = r_m - r_h
    eps = c * (kc / k) * (1.0 - r_h)
    adj = diff + eps

    q = float(np.quantile(adj, alpha))
    p = float((1 + np.sum(adj <= 0)) / (len(adj) + 1))

    warnings = []
    if r_h.mean() < LOW_AGREEMENT:
        warnings.append(
            f"human agreement is low ({r_h.mean():.2f} < {LOW_AGREEMENT}); a pass is weak evidence of a useful signal"
        )
    if n < 100:
        warnings.append(f"only {n} items; verdicts on fewer than about 100 items are unstable")
    if enc.n_dropped:
        warnings.append(f"{enc.n_dropped} item(s) dropped: {enc.drop_reasons}")

    return AltraResult(
        passed=q > 0,
        p_value=p,
        q_alpha=q,
        mean_delta=float(diff.mean()),
        mean_delta_adj=float(adj.mean()),
        agreement_human=float(r_h.mean()),
        agreement_mixed=float(r_m.mean()),
        margin=float(eps.mean()),
        n_items=n,
        n_dropped=enc.n_dropped,
        alpha=alpha,
        c=c,
        k=k,
        kc=kc,
        B=int(len(adj)),
        metric=metric,
        warnings=warnings,
        delta_adj_draws=adj if keep_draws else None,
    )
