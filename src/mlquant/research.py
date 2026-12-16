"""Public panel-to-factor API. Factor rows are signal dates, never label dates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .backtest import adjust_pvalues, daily_factor_ic, ic_mean_inference
from .data.loaders import _REQUIRED_ALIASES, _OPTIONAL_ALIASES
from .data.panel import Panel
from .features import LEGACY_REGISTRY, cs_zscore, iter_legacy_factors, limit_move_mask, ts_std
from .features.target import forward_return

DEFAULT = ("momentum", "volatility")


def read_csv(path: str | Path, *, sep=None) -> Panel:
    """Read comma/tab long data. Require date, ticker, open, high, low, close, volume and vwap.

    Wind aliases are accepted. Omit missing rows rather than filling prices.
    Preserve full ticker strings, including leading zeroes and exchange suffixes.
    """
    if sep is None:
        with open(path, encoding="utf-8-sig") as stream:
            sep = "\t" if "\t" in stream.readline() else ","
    frame = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
    if frame.empty:
        raise ValueError("empty panel")
    aliases = {
        "date": ("date", "TRADE_DT"),
        "ticker": ("ticker", "S_INFO_WINDCODE"),
        **_REQUIRED_ALIASES,
        **_OPTIONAL_ALIASES,
    }
    columns = {}
    for key, options in aliases.items():
        found = [s for s in options if s in frame]
        if len(found) > 1 or (not found and key not in _OPTIONAL_ALIASES):
            raise ValueError(f"expected one {key} column from {options}")
        if found:
            columns[key] = frame[found[0]].str.strip()
    dates = pd.to_datetime(columns.pop("date"), errors="raise")
    tickers = columns.pop("ticker")
    if dates.isna().any() or tickers.eq("").any() or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("daily dates and nonempty tickers required")
    index = pd.MultiIndex.from_arrays([dates, tickers])
    if index.has_duplicates:
        raise ValueError("duplicate date/ticker")
    if ("limit_up" in columns) != ("limit_down" in columns):
        raise ValueError("supply both limit_up and limit_down")
    fields = {}
    for key, column in columns.items():
        data = pd.to_numeric(column, errors="raise").to_numpy(dtype=np.float32)
        if (
            not np.isfinite(data).all()
            or (data < 0).any()
            or (key not in ("volume", "amount") and (data == 0).any())
        ):
            raise ValueError(f"invalid {key} on an observed row")
        grid = pd.Series(data, index=index).unstack().sort_index().sort_index(axis=1)
        fields[key] = torch.from_numpy(grid.fillna(0).to_numpy(dtype=np.float32, copy=True))
    if (fields["high"] < torch.maximum(fields["open"], fields["close"])).any() or (
        fields["low"] > torch.minimum(fields["open"], fields["close"])
    ).any():
        raise ValueError("inconsistent OHLC range")
    if (
        "limit_up" in fields
        and ((fields["limit_up"] <= fields["limit_down"]) & (fields["close"] > 0)).any()
    ):
        raise ValueError("inverted price limits")
    return Panel.from_tensors(
        dates=grid.index.to_numpy(),
        stocks=grid.columns.to_numpy(),
        fields=fields,
        mask=fields["close"] > 0,
    )


def factor_names():
    """Registered factors plus two 20-row return descriptors."""
    return tuple(LEGACY_REGISTRY) + DEFAULT


@dataclass(frozen=True)
class Factors:
    panel: Panel
    names: tuple[str, ...]
    values: torch.Tensor
    mask: torch.Tensor


def _descriptors(panel, names, block_size):
    # Stock tiles retain the entire time history. Normalize only AFTER reassembly.
    size = block_size or panel.n_stocks
    buffers = {
        name: (torch.zeros_like(panel.close), torch.zeros_like(panel.mask)) for name in names
    }
    for left in range(0, panel.n_stocks, size):
        cols = slice(left, left + size)
        close, mask = panel.close[:, cols], panel.mask[:, cols]
        if "momentum" in names:
            x, ok = buffers["momentum"]
            x[20:, cols] = close[20:] / close[:-20].clamp_min(1e-9) - 1
            ok[20:, cols] = mask[20:] & mask[:-20]
        if "volatility" in names:
            x, ok = buffers["volatility"]
            ret = close[1:] / close[:-1].clamp_min(1e-9) - 1
            x[1:, cols], ok[1:, cols] = ts_std(ret, mask[1:] & mask[:-1], 20)
    for name, (values, valid) in buffers.items():
        yield name, values, valid


@torch.no_grad()
def factors(
    panel,
    names=DEFAULT,
    *,
    device=None,
    mask_first=True,
    limit_pct=0.098,
    block_size=None,
    offload=False,
):
    """Return [T,N,F] z-scores and per-factor masks. names=None selects all 213.

    Momentum is 20-row endpoint return. Volatility uses eligible adjacent returns.
    block_size bounds temporary stock width for these two descriptors only.
    offload copies each completed column to host, including registered factors.
    On MPS the FP64 EWMA recurrence runs on CPU.
    mask_first=False is an output-only diagnostic. Bands override the return proxy.
    """
    if isinstance(names, str):
        names = (names,)
    names = tuple(LEGACY_REGISTRY) if names is None else tuple(names)
    if not names or len(set(names)) != len(names) or set(names) - set(factor_names()):
        raise ValueError("select unique names from mlquant.factor_names()")
    if block_size is not None and (type(block_size) is not int or block_size < 1):
        raise ValueError("block_size must be positive")
    if not np.isfinite(limit_pct) or limit_pct <= 0:
        raise ValueError("limit_pct must be finite and positive")
    if panel.n_dates < 21 and set(names).intersection(DEFAULT):
        raise ValueError("20-row descriptors need at least 21 dates")
    original = panel.to(device or panel.device)
    eligible = limit_move_mask(original, limit_pct=limit_pct)
    inputs = replace(original, mask=eligible) if mask_first else original
    target = "cpu" if offload else original.device
    shape = (*eligible.shape, len(names))
    values = torch.empty(shape, device=target, dtype=original.close.dtype)
    masks = torch.empty(shape, device=target, dtype=torch.bool)

    def save(name, x, valid):
        k = names.index(name)
        ok = valid & eligible & torch.isfinite(x)
        normalized = x if name in LEGACY_REGISTRY else cs_zscore(x.masked_fill(~ok, 0), ok)[0]
        values[:, :, k].copy_(normalized.masked_fill(~ok, 0))
        masks[:, :, k].copy_(ok)

    simple = [n for n in names if n in DEFAULT]
    if simple:
        for item in _descriptors(inputs, simple, block_size):
            save(*item)
    registered = tuple(n for n in names if n not in DEFAULT)
    if registered:
        for item in iter_legacy_factors(inputs, names=registered, neutralize=True):
            save(*item)
    return Factors(panel.to(target), names, values, masks)


def evaluate(batch: Factors, horizon=1, *, min_assets=3):
    """Retrospective IC and RankIC, calendar HAC and joint BY correction."""
    y, valid = forward_return(batch.panel, horizon)
    result = []
    for i, name in enumerate(batch.names):
        pairs = (batch.values[:, :, i], y, batch.mask[:, :, i], valid)
        if y.device.type == "mps":
            pairs = tuple(t.cpu() for t in pairs)
        daily = daily_factor_ic(*pairs, min_assets=min_assets)
        for metric, series in (("IC", daily.ic), ("RankIC", daily.rank_ic)):
            stat = ic_mean_inference(series.cpu().numpy(), horizon=horizon)
            result.append(
                dict(
                    factor=name,
                    metric=metric,
                    mean=stat.mean,
                    dates=stat.valid_dates,
                    status=stat.status,
                    p=stat.p_value,
                    lag=stat.max_lag,
                )
            )
    for row, q in zip(result, adjust_pvalues([r["p"] for r in result])):
        row["q_by"] = float(q) if np.isfinite(q) else None
    return result
