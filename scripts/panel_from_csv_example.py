"""Build a mask-aware Panel from a tiny in-memory CSV.

This is a synthetic arithmetic example, not market data or investment evidence.
It shows the parsing rules a loader follows before calling
:meth:`Panel.from_tensors`:

* rows are ordered chronologically by date, even when the CSV is shuffled;
* columns follow the explicit ticker order the caller asks for;
* a date/ticker pair missing from the CSV stays masked instead of being
  forward-filled.

Run from a source checkout after installing the package:

    python scripts/panel_from_csv_example.py
"""
from __future__ import annotations

import csv
import io
from typing import Sequence

import torch

from mlquant.data.panel import Panel

CSV_TEXT = """date,ticker,close
2024-01-03,AAA,10.30
2024-01-01,AAA,10.00
2024-01-02,AAA,10.10
2024-01-04,AAA,10.40
2024-01-03,BBB,20.30
2024-01-01,BBB,20.00
2024-01-04,BBB,20.40
"""

TICKERS = ("AAA", "BBB")


def panel_from_csv(csv_text: str, tickers: Sequence[str]) -> Panel:
    """Parse ``date,ticker,close`` rows into a Panel with a gap row masked."""
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    dates = sorted({row["date"] for row in rows})
    date_index = {date: i for i, date in enumerate(dates)}
    ticker_index = {ticker: i for i, ticker in enumerate(tickers)}
    n_dates, n_tickers = len(dates), len(tickers)

    close = torch.zeros((n_dates, n_tickers), dtype=torch.float32)
    mask = torch.zeros((n_dates, n_tickers), dtype=torch.bool)
    for row in rows:
        t = date_index[row["date"]]
        n = ticker_index[row["ticker"]]
        close[t, n] = float(row["close"])
        mask[t, n] = True

    fields = {
        "open": close.clone(),
        "high": close.clone(),
        "low": close.clone(),
        "close": close,
        "volume": mask.to(torch.float32),
        "vwap": close.clone(),
    }
    return Panel.from_tensors(dates, tickers, fields, mask)


def main() -> None:
    panel = panel_from_csv(CSV_TEXT, TICKERS)

    # The CSV lists rows out of order; the panel is chronological.
    assert panel.dates.tolist() == [
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
    ]
    # Columns follow TICKERS, not first appearance in the CSV.
    assert panel.stocks.tolist() == ["AAA", "BBB"]
    assert tuple(panel.mask.shape) == (4, 2)
    assert panel.mask[:, 0].tolist() == [True, True, True, True]
    # BBB has no row for 2024-01-02: that cell is masked, not carried forward.
    assert panel.mask[:, 1].tolist() == [True, False, True, True]
    assert panel.close[1, 1].item() == 0.0
    assert abs(panel.close[2, 0].item() - 10.30) < 1e-6

    print("dates:", panel.dates.tolist())
    print("tickers:", panel.stocks.tolist())
    print("mask:", panel.mask.tolist())


if __name__ == "__main__":
    main()
