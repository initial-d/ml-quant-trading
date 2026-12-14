"""Matched synthetic controls. See docs/benchmarking.md for the protocol."""

import argparse
import json
import platform
import statistics
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from mlquant.backtest import run_constrained_backtest, run_self_financing_backtest
from mlquant.features import ts_mean


def rolling_case(shape, window=20):
    rng = np.random.default_rng(42)
    prices = rng.normal(100, 3, shape)
    observed = rng.random(shape) >= 0.05
    eligible = observed & (rng.random(shape) >= 0.03)
    eligible[:window, 0] = False
    x, mask = torch.from_numpy(prices), torch.from_numpy(eligible)
    frame, valid = pd.DataFrame(prices), pd.DataFrame(eligible)

    def pandas_mean():
        result = frame.where(valid).rolling(window, min_periods=1).mean()
        result.iloc[: window - 1] = np.nan
        return result.to_numpy()

    def torch_mean():
        values, ok = ts_mean(x, mask, window)
        return values.masked_fill(~ok, torch.nan).numpy()

    reference, actual = pandas_mean(), torch_mean()
    np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=0)
    late, ok = ts_mean(x, torch.from_numpy(observed), window)
    shared = eligible & ok.numpy() & np.isfinite(actual)
    delta = np.abs(late.numpy()[shared] - actual[shared])
    return (pandas_mean, torch_mean), {
        "shape": shape,
        "max_abs_error": float(np.nanmax(abs(reference - actual))),
        "eligible_outputs": int(shared.sum()),
        "changed_by_mask_order": int((delta > 1e-10).sum()),
    }


def qlib_case():
    from importlib.metadata import version

    from qlib.data.ops import Mean

    class Column:
        def load(self, *args, **kwargs):
            return pd.Series([100.0, 100.0, np.nan, 102.0, 99.0, 104.0])

    series = Column().load()
    # Invoke Qlib's operator directly to bypass provider and expression caches.
    raw = Mean(Column(), 3)._load_internal("synthetic", 0, 5, "day")
    x = torch.tensor(series.values[:, None])
    values, ok = ts_mean(x, torch.isfinite(x), 3)
    result = values.masked_fill(~ok, torch.nan).flatten().numpy()
    np.testing.assert_allclose(raw.values[2:], result[2:], rtol=0, atol=1e-10)
    return {
        "pyqlib": version("pyqlib"),
        "qlib": raw.tolist(),
        "mlquant": [float(v) if np.isfinite(v) else None for v in result],
    }


def fills_case():
    targets = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    returns = np.array([[0.0, 0.0], [0.0, 0.0], [-0.1, 0.1]])
    sell = np.ones_like(targets, dtype=bool)
    sell[1, 0] = False
    full = run_self_financing_backtest(targets, returns, costs_bps=0)
    locked = run_constrained_backtest(targets, returns, sell_allowed=sell, costs_bps=0)
    np.testing.assert_allclose(locked.weights[1], [1, 0])
    return {"full": full.cumulative_equity.tolist(), "blocked": locked.cumulative_equity.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qlib", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = {
        "sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if platform.system() == "Darwin"
        else platform.processor() or platform.machine(),
        "device": "CPU only",
        "cuda_available": torch.cuda.is_available(),
        "torch": torch.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "data": "synthetic, seed 42",
        "cost_bps": 0,
        "fills": fills_case(),
        "cases": [],
    }
    if args.qlib:
        report["qlib"] = qlib_case()
    for shape in [(250, 50), (750, 200), (750, 1000)]:
        methods, case = rolling_case(shape)
        samples = {"pandas": [], "torch": []}
        pairs = list(zip(samples, methods))
        for i in range(12):
            for name, method in pairs[:: 1 if i % 2 == 0 else -1]:
                start = time.perf_counter_ns()
                method()
                if i >= 2:
                    samples[name].append((time.perf_counter_ns() - start) / 1e6)
        case["samples_ms"] = samples
        case["median_ms"] = {key: statistics.median(vals) for key, vals in samples.items()}
        report["cases"].append(case)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
