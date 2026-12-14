import numpy as np

from scripts.compare_research import fills_case, rolling_case


def test_matched_rolling_controls():
    (pandas_mean, torch_mean), stats = rolling_case((70, 10))
    for values in (pandas_mean(), torch_mean()):
        assert np.isnan(values[:19]).all()
        assert np.isnan(values[19, 0])
    assert 0 < stats["changed_by_mask_order"] < stats["eligible_outputs"]
    assert stats["max_abs_error"] < 1e-10


def test_blocked_sale_changes_reopening_exposure():
    paths = fills_case()
    np.testing.assert_allclose(paths["full"], [1, 1, 1.1])
    np.testing.assert_allclose(paths["blocked"], [1, 1, 0.9])
