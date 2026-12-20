import numpy as np
import pytest

from judgeaudit import altra_test


def make_task(rng, n_items=200, n_levels=4, humans=5, human_noise=0.3):
    truth = rng.integers(0, n_levels, n_items)

    def annotate(noise):
        flip = rng.random(n_items) < noise
        wrong = (truth + rng.integers(1, n_levels, n_items)) % n_levels
        return np.where(flip, wrong, truth)

    human = [[int(x) for x in row] for row in zip(*[annotate(human_noise) for _ in range(humans)])]
    return human, annotate


def test_better_judge_passes_and_much_worse_judge_fails():
    wins, losses = 0, 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        human, annotate = make_task(rng)
        wins += altra_test(human, [int(x) for x in annotate(0.1)], seed=seed).passed
        losses += altra_test(human, [int(x) for x in annotate(0.65)], seed=seed).passed
    assert wins >= 7
    assert losses == 0


def test_seed_gives_identical_result():
    human, annotate = make_task(np.random.default_rng(3))
    judge = [int(x) for x in annotate(0.3)]
    a = altra_test(human, judge, seed=11)
    b = altra_test(human, judge, seed=11)
    assert (a.q_alpha, a.p_value) == (b.q_alpha, b.p_value)


def test_larger_margin_never_hurts():
    human, annotate = make_task(np.random.default_rng(4))
    judge = [int(x) for x in annotate(0.5)]
    tight = altra_test(human, judge, c=0.05, seed=1)
    loose = altra_test(human, judge, c=0.3, seed=1)
    assert loose.q_alpha > tight.q_alpha


def test_warnings_for_low_agreement_and_small_sample():
    rng = np.random.default_rng(5)
    human, annotate = make_task(rng, n_items=60, human_noise=0.7)
    res = altra_test(human, [int(x) for x in annotate(0.5)], seed=0)
    text = " ".join(res.warnings)
    assert "agreement is low" in text
    assert "only 60 items" in text


def test_no_variation_is_reported():
    human = [[1, 1, 1]] * 30
    with pytest.raises(ValueError, match="no variation|almost no variation"):
        altra_test(human, [1] * 30)


def test_rejects_bad_arguments():
    human, annotate = make_task(np.random.default_rng(6))
    judge = [int(x) for x in annotate(0.3)]
    with pytest.raises(ValueError):
        altra_test(human, judge, alpha=0.7)
    with pytest.raises(ValueError):
        altra_test(human, judge, k=2)
