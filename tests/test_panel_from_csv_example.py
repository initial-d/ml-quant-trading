"""The two-asset CSV example keeps chronological order and masks its gap."""
from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "panel_from_csv_example.py"
spec = importlib.util.spec_from_file_location("panel_from_csv_example", SCRIPT)
assert spec is not None and spec.loader is not None
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


def test_panel_from_csv_sorts_dates_and_masks_the_missing_cell():
    panel = example.panel_from_csv(example.CSV_TEXT, example.TICKERS)

    assert panel.dates.tolist() == [
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
    ]
    assert panel.stocks.tolist() == ["AAA", "BBB"]
    assert tuple(panel.mask.shape) == (4, 2)
    assert panel.mask[:, 0].tolist() == [True, True, True, True]
    assert panel.mask[:, 1].tolist() == [True, False, True, True]
    # The missing 2024-01-02 close was not forward-filled from 2024-01-01.
    assert panel.close[1, 1].item() == 0.0


def test_panel_from_csv_keeps_values_and_gap_in_requested_order():
    panel = example.panel_from_csv(example.CSV_TEXT, ("BBB", "AAA"))

    assert panel.stocks.tolist() == ["BBB", "AAA"]
    assert panel.mask[1].tolist() == [False, True]
    assert abs(panel.close[0, 1].item() - 10.00) < 1e-6
    assert abs(panel.close[3, 0].item() - 20.40) < 1e-6
    assert panel.mask.sum().item() == 7
