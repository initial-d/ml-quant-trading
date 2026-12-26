import json

import numpy as np
import pytest

from scripts.compare_research import (
    fills_case,
    polars_case,
    qlib_case,
    rolling_case,
    rolling_inputs,
)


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


def test_explorer_matches_archived_csv():
    import csv
    from pathlib import Path

    docs = Path(__file__).resolve().parents[1] / "docs"
    html = (docs / "explorer.html").read_text(encoding="utf-8")
    rows, _ = json.JSONDecoder().raw_decode(html.split("const rows = ", 1)[1])
    with (docs / "audits/etf20-20261213/cost_sensitivity.csv").open(encoding="utf-8") as f:
        source = list(csv.DictReader(f))
    assert len(rows) == len(source) == 12
    for row, original in zip(rows, source):  # noqa: B905
        assert row["strategy"] == original["strategy"]
        for metric in ("effective_costs_bps", "ann_return", "max_dd", "final_equity", "turnover"):
            assert row[metric] == float(original[metric])


def test_qlib_rolling_mean_missing_window_and_recovery():
    pytest.importorskip("qlib")
    report = json.loads(json.dumps(qlib_case(), allow_nan=False))
    assert report["qlib"][:2] == [100.0, 100.0]
    assert report["mlquant"][:2] == [None, None]
    assert report["all_missing_window"] == {
        "input": [10.0, None, None, None, 14.0, 16.0],
        "window": 3,
        "warmup": {"qlib": [10.0, 10.0], "mlquant": [None, None]},
        "after_warmup": {
            "qlib": [10.0, None, 14.0, 15.0],
            "mlquant": [10.0, None, 14.0, 15.0],
        },
    }


def test_polars_rolling_mean_matches_availability_and_values():
    pytest.importorskip("polars")
    import pandas as pd

    stats = polars_case((70, 10))
    # Count available cells independently: a full 20-row calendar window holding at
    # least one included value. Column one starts with an empty window.
    _, _, eligible = rolling_inputs((70, 10))
    counts = pd.DataFrame(eligible).rolling(20, min_periods=1).sum().to_numpy(copy=True)
    counts[:19] = 0
    assert counts[19, 0] == 0
    assert stats["available_cells"] == int((counts > 0).sum())
    assert stats["max_abs_error"] <= 1e-10
