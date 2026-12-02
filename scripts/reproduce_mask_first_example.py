"""Reproduce the four-day mask-first illustration with the package operators.

This is a synthetic arithmetic check, not market data or investment evidence.
Run from a source checkout after installing the package:

    python -m pip install --upgrade pip
    python -m pip install -e .
    python scripts/reproduce_mask_first_example.py
"""
from __future__ import annotations

import torch

from mlquant.data.panel import Panel
from mlquant.features.bias import apply_limit_mask
from mlquant.features.tensor_factors import ts_mean


def main() -> None:
    close = torch.tensor([[100.0], [100.0], [110.0], [102.0]])
    panel = Panel.from_tensors(
        dates=["day 1", "day 2", "day 3", "day 4"],
        stocks=["example"],
        fields={
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": torch.ones_like(close),
            "vwap": close,
            "limit_up": torch.tensor([[110.0], [110.0], [110.0], [121.0]]),
            "limit_down": torch.tensor([[90.0], [90.0], [90.0], [99.0]]),
        },
        mask=torch.ones_like(close, dtype=torch.bool),
    )

    factor_panel = apply_limit_mask(panel)
    # Filtering only the output on day 3 leaves its close in day 4's window.
    post_values, post_mask = ts_mean(panel.close, panel.mask, window=3)
    post_mask &= factor_panel.mask
    # Masking the input first removes the day 3 close from later windows.
    first_values, first_mask = ts_mean(factor_panel.close, factor_panel.mask, window=3)
    first_mask &= factor_panel.mask

    assert factor_panel.mask[:, 0].tolist() == [False, True, False, True]
    assert bool(post_mask[3, 0]) and bool(first_mask[3, 0])
    assert post_values[3, 0].item() == 104.0
    assert first_values[3, 0].item() == 101.0

    print("Synthetic four-day close:", panel.close[:, 0].tolist())
    print("Factor input mask:", factor_panel.mask[:, 0].tolist())
    print("Day 4, mask after rolling:", post_values[3, 0].item())
    print("Day 4, mask before rolling:", first_values[3, 0].item())


if __name__ == "__main__":
    main()
