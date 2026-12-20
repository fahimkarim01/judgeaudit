"""Encoding of raw labels and sampling of human panels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Sequence

import numpy as np


@dataclass
class Encoded:
    labels: np.ndarray        # (N, Mmax) human codes, padded with -1
    counts: np.ndarray        # (N,) number of human labels per item
    llm: np.ndarray           # (N,) judge code per item
    levels: list              # code -> original label
    n_dropped: int            # items removed before testing
    drop_reasons: dict


def encode(
    human: Sequence[Sequence[Hashable]],
    judge: Sequence[Hashable],
    *,
    levels: Sequence[Hashable] | None = None,
    k: int = 3,
) -> Encoded:
    """Turn labels into integer codes; drop items with no usable judge label or fewer than k human labels."""
    if len(human) != len(judge):
        raise ValueError("human and judge must have the same number of items")

    if levels is None:
        seen = {x for row in human for x in row} | {x for x in judge if x is not None}
        try:
            levels = sorted(seen)
        except TypeError:
            levels = sorted(seen, key=str)
    levels = list(levels)
    code = {lab: i for i, lab in enumerate(levels)}

    rows, llm, reasons = [], [], {"judge_missing_or_invalid": 0, "too_few_human_labels": 0}
    for hs, j in zip(human, judge):
        if j is None or j not in code:
            reasons["judge_missing_or_invalid"] += 1
            continue
        coded = [code[x] for x in hs if x in code]
        if len(coded) < k:
            reasons["too_few_human_labels"] += 1
            continue
        rows.append(coded)
        llm.append(code[j])

    if not rows:
        raise ValueError("no usable items after filtering")

    width = max(len(r) for r in rows)
    padded = np.full((len(rows), width), -1, dtype=np.int16)
    for i, r in enumerate(rows):
        padded[i, : len(r)] = r
    counts = np.array([len(r) for r in rows], dtype=np.int64)
    return Encoded(
        labels=padded,
        counts=counts,
        llm=np.array(llm, dtype=np.int16),
        levels=levels,
        n_dropped=len(human) - len(rows),
        drop_reasons=reasons,
    )


def draw_panels(
    rng: np.random.Generator,
    labels: np.ndarray,
    counts: np.ndarray,
    item_idx: np.ndarray,
    k: int,
) -> np.ndarray:
    """Draw k labels per item without replacement, fresh for every slot (repeats of an item get new draws).

    item_idx is (B, N); the result is (B, N, k).
    """
    m = counts[item_idx]
    picks: list[np.ndarray] = []
    for j in range(k):
        u = (rng.random(m.shape) * (m - j)).astype(np.int64)
        u = np.minimum(u, m - j - 1)
        if picks:
            prev = np.sort(np.stack(picks, axis=-1), axis=-1)
            for c in range(prev.shape[-1]):
                u = u + (u >= prev[..., c])
        picks.append(u)
    pos = np.stack(picks, axis=-1)
    return labels[item_idx[..., None], pos].astype(np.int64)
