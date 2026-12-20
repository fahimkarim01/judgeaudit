"""Synthetic annotation tasks for checking the operating characteristics of the test."""
from __future__ import annotations

import numpy as np

from .altra import altra_test


def simulate_task(
    rng: np.random.Generator,
    n_items: int,
    n_levels: int,
    n_annotators: int,
    human_noise: float,
    judge_noise: float,
):
    """Every annotator and the judge report a latent true label, or with probability `noise` another label."""
    truth = rng.integers(0, n_levels, n_items)

    def annotate(noise: float, rows: int) -> np.ndarray:
        flip = rng.random((rows, n_items)) < noise
        wrong = (truth + rng.integers(1, n_levels, (rows, n_items))) % n_levels
        return np.where(flip, wrong, truth)

    human = annotate(human_noise, n_annotators).T
    judge = annotate(judge_noise, 1)[0]
    return human.tolist(), judge.tolist()


def pass_rate(
    human_noise: float,
    judge_noise: float,
    *,
    reps: int = 100,
    n_items: int = 200,
    n_levels: int = 4,
    n_annotators: int = 6,
    seed: int = 0,
    **test_kwargs,
) -> float:
    """Share of simulated tasks on which the test lets the judge pass."""
    rng = np.random.default_rng(seed)
    passed = 0
    for r in range(reps):
        human, judge = simulate_task(rng, n_items, n_levels, n_annotators, human_noise, judge_noise)
        passed += altra_test(human, judge, seed=seed * 100003 + r, **test_kwargs).passed
    return passed / reps
