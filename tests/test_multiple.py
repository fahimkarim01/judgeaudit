import numpy as np
import pytest

from judgeaudit.multiple import adjust_pvalues, audit_judges


def test_holm_matches_hand_computation():
    got = adjust_pvalues([0.01, 0.04, 0.03], "holm")
    assert np.allclose(got, [0.03, 0.06, 0.06])


def test_bh_matches_hand_computation():
    got = adjust_pvalues([0.01, 0.04, 0.03], "bh")
    assert np.allclose(got, [0.03, 0.04, 0.04])


def test_adjusted_never_below_raw_and_capped_at_one():
    p = np.array([0.2, 0.5, 0.9, 0.001])
    for method in ("holm", "bh"):
        adj = adjust_pvalues(p, method)
        assert np.all(adj >= p - 1e-12) and np.all(adj <= 1.0)


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        adjust_pvalues([0.1], "bonferroni")


def test_audit_judges_flags_good_and_bad_judge():
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 4, 200)

    def noisy(p):
        flip = rng.random(200) < p
        return np.where(flip, (truth + rng.integers(1, 4, 200)) % 4, truth)

    human = [[int(x) for x in row] for row in zip(*[noisy(0.3) for _ in range(5)])]
    judges = {"good": [int(x) for x in noisy(0.1)], "bad": [int(x) for x in noisy(0.7)]}
    out = {v.name: v for v in audit_judges(human, judges, B=200, B_refine=600)}
    assert out["good"].passed_adjusted
    assert not out["bad"].passed_raw
    assert out["bad"].p_adjusted >= out["bad"].result.p_value
