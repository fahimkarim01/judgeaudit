import itertools

import numpy as np
import pytest

from judgeaudit.agreement import disagreement_matrix, krippendorff_alpha


def alpha_by_pairs(panel, delta):
    """Slow reference: Krippendorff's alpha written directly from pairs of values."""
    n_items, k = panel.shape
    d_obs = 0.0
    for row in panel:
        for r, s in itertools.permutations(range(k), 2):
            d_obs += delta[row[r], row[s]]
    d_obs /= n_items * k * (k - 1)

    values = panel.ravel()
    n = len(values)
    d_exp = sum(delta[a, b] for a, b in itertools.permutations(values, 2)) / (n * (n - 1))
    return 1.0 - d_obs / d_exp


@pytest.mark.parametrize("metric", ["nominal", "ordinal"])
@pytest.mark.parametrize("n_levels,k", [(2, 3), (4, 3), (5, 4), (7, 3)])
def test_matches_reference(metric, n_levels, k):
    rng = np.random.default_rng(n_levels * 10 + k)
    delta = disagreement_matrix(n_levels, metric)
    panel = rng.integers(0, n_levels, size=(25, k))
    fast = krippendorff_alpha(panel, delta)
    assert fast == pytest.approx(alpha_by_pairs(panel, delta), abs=1e-12)


def test_known_values():
    delta = disagreement_matrix(2)
    assert krippendorff_alpha(np.array([[0, 0], [1, 1]]), delta) == pytest.approx(1.0)
    assert krippendorff_alpha(np.array([[0, 1], [1, 0]]), delta) == pytest.approx(-0.5)


def test_batch_shape_and_undefined_case():
    delta = disagreement_matrix(3)
    rng = np.random.default_rng(0)
    batch = rng.integers(0, 3, size=(6, 40, 3))
    out = krippendorff_alpha(batch, delta)
    assert out.shape == (6,)
    constant = np.zeros((1, 10, 3), dtype=int)
    assert np.isnan(krippendorff_alpha(constant, delta)[0])


def test_ordinal_penalises_distant_disagreement_more():
    delta = disagreement_matrix(5, "ordinal")
    near = np.array([[0, 1], [2, 3], [4, 4], [1, 1]])
    far = np.array([[0, 4], [2, 3], [4, 0], [1, 1]])
    assert krippendorff_alpha(near, delta) > krippendorff_alpha(far, delta)
