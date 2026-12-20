import numpy as np
import pytest

from judgeaudit.panels import draw_panels, encode


def test_draw_is_without_replacement_and_uniform():
    rng = np.random.default_rng(1)
    n_items, m, k = 6, 5, 3
    # every item holds the distinct labels 0..4, so duplicates would show as repeated values
    labels = np.tile(np.arange(m), (n_items, 1)).astype(np.int16)
    counts = np.full(n_items, m)
    idx = np.tile(np.arange(n_items), (4000, 1))
    panels = draw_panels(rng, labels, counts, idx, k)
    assert panels.shape == (4000, n_items, k)
    sorted_panels = np.sort(panels, axis=-1)
    assert (np.diff(sorted_panels, axis=-1) > 0).all()
    freq = np.bincount(panels.ravel(), minlength=m) / panels.size
    assert freq == pytest.approx(np.full(m, 1 / m), abs=0.01)


def test_item_with_exactly_k_labels_uses_all_of_them():
    rng = np.random.default_rng(2)
    labels = np.array([[3, 1, 2, -1, -1], [0, 0, 1, 2, 4]], dtype=np.int16)
    counts = np.array([3, 5])
    idx = np.zeros((50, 1), dtype=int)
    panels = draw_panels(rng, labels, counts, idx, 3)
    assert (np.sort(panels[:, 0, :], axis=-1) == [1, 2, 3]).all()


def test_encode_drops_unusable_items():
    human = [[1, 2, 2], [1, 2], [3, 3, 3, 1], [2, 2, 2]]
    judge = [1, 2, None, 9]
    enc = encode(human, judge, levels=[1, 2, 3], k=3)
    assert len(enc.counts) == 1            # only the first item survives
    assert enc.n_dropped == 3
    assert enc.drop_reasons == {"judge_missing_or_invalid": 2, "too_few_human_labels": 1}


def test_encode_rejects_empty_result():
    with pytest.raises(ValueError):
        encode([[1, 2]], [1], k=3)
