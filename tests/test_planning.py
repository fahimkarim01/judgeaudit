import numpy as np

from judgeaudit.planning import items_needed, stability_curve


def test_items_needed_picks_first_size_that_agrees():
    assert items_needed({50: 0.4, 100: 0.95, 200: 1.0}, True) == 100
    assert items_needed({50: 0.6, 100: 0.08, 200: 0.0}, False) == 100


def test_items_needed_none_when_never_reached():
    assert items_needed({50: 0.5, 100: 0.6}, True) is None


def test_stability_curve_skips_sizes_larger_than_data_and_is_reproducible():
    rng = np.random.default_rng(1)
    truth = rng.integers(0, 3, 120)
    human = [[int(t) if rng.random() > 0.25 else int((t + 1) % 3) for _ in range(4)] for t in truth]
    judge = [int(t) for t in truth]
    a = stability_curve(human, judge, [40, 80, 500], reps=6, seed=2, B=60)
    b = stability_curve(human, judge, [40, 80, 500], reps=6, seed=2, B=60)
    assert set(a) == {40, 80}
    assert a == b
    assert all(0.0 <= v <= 1.0 for v in a.values())
