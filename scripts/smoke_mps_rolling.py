"""Compare the default rolling mean on CPU and Apple MPS.

This is a small device smoke check, separate from the protocol-v1 benchmark.
It uses one seeded FP32 input and transfers the same values and mask to MPS.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from mlquant.features import ts_mean


def run_smoke(*, seed: int = 42, n_dates: int = 250, n_stocks: int = 50, window: int = 20) -> dict[str, object]:
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable on this host")
    rng = np.random.default_rng(seed)
    values = rng.normal(100.0, 3.0, (n_dates, n_stocks)).astype(np.float32)
    mask = rng.random((n_dates, n_stocks)) >= 0.05
    cpu_values, cpu_ok = ts_mean(torch.from_numpy(values), torch.from_numpy(mask), window)
    mps_values, mps_ok = ts_mean(
        torch.from_numpy(values).to("mps"), torch.from_numpy(mask).to("mps"), window
    )
    if mps_values.device.type != "mps" or mps_ok.device.type != "mps":
        raise RuntimeError("MPS rolling mean silently fell back to another device")
    cpu_ok_np = cpu_ok.numpy()
    mps_ok_np = mps_ok.cpu().numpy()
    np.testing.assert_array_equal(cpu_ok_np, mps_ok_np)
    valid = cpu_ok_np
    max_abs_error = float(
        np.max(np.abs(cpu_values.numpy()[valid] - mps_values.cpu().numpy()[valid]))
    )
    return {
        "device": "mps",
        "seed": seed,
        "shape": [n_dates, n_stocks],
        "window": window,
        "available_cells": int(valid.sum()),
        "max_abs_error": max_abs_error,
        "mask_equal": True,
        "dtype": str(values.dtype),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-dates", type=int, default=250)
    parser.add_argument("--n-stocks", type=int, default=50)
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(run_smoke(**vars(args)), sort_keys=True))


if __name__ == "__main__":
    main()
