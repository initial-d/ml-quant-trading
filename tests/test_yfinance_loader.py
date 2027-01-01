"""Offline tests for the yfinance Panel adapter."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mlquant.data import load_yfinance_panel


def _download_frame(tickers: list[str]) -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", periods=2, freq="D")
    fields = {
        "Open": [[10.0, 20.0], [11.0, 21.0]],
        "High": [[12.0, 22.0], [13.0, 23.0]],
        "Low": [[9.0, 19.0], [10.0, 20.0]],
        "Close": [[11.0, 21.0], [12.0, 22.0]],
        "Volume": [[100.0, 200.0], [110.0, 210.0]],
    }
    columns = pd.MultiIndex.from_product([fields, tickers])
    values = np.column_stack([np.asarray(fields[field])[:, i] for field in fields for i in range(len(tickers))])
    return pd.DataFrame(values, index=dates, columns=columns)


def test_yfinance_download_is_pinned_and_duplicate_tickers_are_removed(monkeypatch):
    calls = {}

    def download(tickers, **kwargs):
        calls["tickers"] = tickers
        calls["kwargs"] = kwargs
        return _download_frame(tickers)

    monkeypatch.setattr(
        "mlquant.data.yfinance_loader.require",
        lambda name: SimpleNamespace(download=download),
    )

    panel = load_yfinance_panel(["AAA", "AAA", "BBB"], "2024-01-01", "2024-01-04")

    assert calls["tickers"] == ["AAA", "BBB"]
    assert calls["kwargs"] == {
        "start": "2024-01-01",
        "end": "2024-01-04",
        "auto_adjust": False,
        "actions": False,
        "progress": False,
        "threads": False,
        "group_by": "column",
    }
    assert panel.stocks.tolist() == ["AAA", "BBB"]
    assert panel.mask.all()
    assert panel.vwap[0].tolist() == [10.5, 20.5]
    panel.assert_consistent()


def test_yfinance_rejects_disabled_vwap_proxy(monkeypatch):
    monkeypatch.setattr(
        "mlquant.data.yfinance_loader.require",
        lambda name: SimpleNamespace(download=lambda *args, **kwargs: _download_frame(["AAA"])),
    )

    with pytest.raises(ValueError, match="proxy_vwap=True"):
        load_yfinance_panel(["AAA"], "2024-01-01", "2024-01-04", proxy_vwap=False)
