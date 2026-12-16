"""Offline matched operator and factor benchmarks. Use --help for the protocol."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import mlquant as mq
from mlquant.cli.study import environment
from mlquant.data.synthetic import SyntheticConfig, make_synthetic_panel
from mlquant.features import cs_rank, ts_mean, ts_std


def fixture(rows, assets):
    rng = np.random.default_rng(42)
    data = rng.normal(100, 3, (rows, assets)).round(1).astype(np.float32)
    data[rng.random(data.shape) < 0.08] = np.nan
    data[:24, 0] = np.nan
    data[25] = np.nan
    data[26, :2] = 100
    return data


def operator(backend, kind, data, device):
    if backend == "mlquant":
        x = torch.tensor(data, device=device)
        valid = torch.isfinite(x)

        def run():
            if kind == "rank":
                values, mask = cs_rank(x, valid)
            else:
                values, mask = (ts_mean if kind == "mean" else ts_std)(x, valid, 20)
            return values.masked_fill(~mask, torch.nan).cpu().numpy()

        return run
    frame = pd.DataFrame(data)
    if backend == "pandas":
        if kind == "rank":
            return lambda: frame.rank(axis=1, pct=True).to_numpy()
        return lambda: getattr(frame.rolling(20, min_periods=1), kind)().to_numpy()
    if backend == "polars":
        import polars as pl

        if kind == "rank":
            transposed = pl.DataFrame(data.T.copy(), orient="row", nan_to_null=True)
            return lambda: (
                transposed.select(pl.all().rank("average") / pl.all().count()).to_numpy().T
            )
        wide = pl.DataFrame(data, orient="row", nan_to_null=True)
        expr = getattr(pl.all(), "rolling_" + kind)(window_size=20, min_samples=1)
        return lambda: wide.select(expr).to_numpy()
    if kind == "rank":
        from qlib.data.dataset.processor import CSRankNorm

        index = pd.MultiIndex.from_product(
            [frame.index, frame.columns], names=["datetime", "instrument"]
        )
        long = pd.DataFrame({"value": data.ravel()}, index=index)
        return lambda: CSRankNorm()(long.copy()).values.reshape(data.shape) / 3.46 + 0.5
    from qlib.data.ops import Mean, Std

    class Column:
        def __init__(self, x):
            self.x = x

        def load(self, *args, **kwargs):
            return self.x

    op = Mean if kind == "mean" else Std
    ops = [op(Column(frame[i]), 20) for i in frame]
    return lambda: np.column_stack(
        [o._load_internal("synthetic", 0, len(data) - 1, "day").values for o in ops]
    )


def measure(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = fixture(args.rows, args.assets)
    if args.kind == "factors":
        panel = make_synthetic_panel(
            SyntheticConfig(n_dates=args.rows, n_stocks=args.assets, seed=42)
        )

        def run():
            batch = mq.factors(panel, device=args.device, block_size=args.tile, offload=True)
            return batch.values.masked_fill(~batch.mask, torch.nan).numpy()
    else:
        run = operator(args.worker, args.kind, data, args.device)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(args.repeat + 2):
        start = time.perf_counter_ns()
        out = run()
        if i >= 2:
            times.append((time.perf_counter_ns() - start) / 1e6)
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    except ImportError:
        peak = None
    reference = mq.factors(panel) if args.kind == "factors" else None
    ref = (
        reference.values.masked_fill(~reference.mask, torch.nan).numpy()
        if reference
        else operator("pandas", args.kind, data, "cpu")()
    )
    skip = 19 if args.kind in ("mean", "std") else 0
    warm = int(np.isfinite(out[:skip]).sum())
    actual, expected = out[skip:], ref[skip:]
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5, equal_nan=True)
    valid = np.isfinite(expected)
    median = statistics.median(times)
    result = dict(
        backend=args.worker,
        device=args.device,
        operation=args.kind,
        tile=args.tile,
        samples_ms=times,
        median_ms=median,
        cells_per_second=data.size * 1000 / median,
        peak_process_rss_bytes=peak,
        finite_warmup=warm,
        aligned_cells=int(valid.sum()),
        max_error=float(np.max(np.abs(actual[valid] - expected[valid]))),
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
        environment=environment(args.device),
    )
    if args.worker in ("polars", "qlib"):
        result["version"] = version("pyqlib" if args.worker == "qlib" else "polars")
    print(json.dumps(result, allow_nan=False))


def registry_check(device):
    """Report rank-sensitive divergences separately from tolerance-gated operators."""
    config = SyntheticConfig(n_dates=160, n_stocks=40, annual_vol=0.60, halt_prob=0.02, seed=42)
    p = make_synthetic_panel(config)
    ref = mq.factors(p, None)
    actual = mq.factors(p, None, device=device, offload=True)
    shared = ref.mask & actual.mask
    delta = (ref.values - actual.values).abs().masked_fill(~shared, 0)
    peak = delta.amax((0, 1))
    return dict(
        device=device,
        shape=list(delta.shape),
        synthetic=vars(config),
        mask_changes=int((actual.mask != ref.mask).sum()),
        max_abs_by_factor=dict(zip(ref.names, peak.tolist())),
        changed_above_0_0001=[name for name, v in zip(ref.names, peak) if v > 1e-4],
        note="Absolute z-score differences above 0.0001 are flagged. Ranking can amplify reduction-order effects. MPS uses CPU for FP64 EWMA.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=250)
    parser.add_argument("--assets", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default="cpu",
        help="Also run MLQuant on this device. Results include transfer to host.",
    )
    parser.add_argument(
        "--optional", action="store_true", help="Require pyqlib 0.9.7 and polars >=1.21"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--worker", choices=["pandas", "polars", "qlib", "mlquant"], help=argparse.SUPPRESS
    )
    parser.add_argument("--kind", help=argparse.SUPPRESS)
    parser.add_argument("--tile", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rows < 30 or args.assets < 3 or args.repeat < 1:
        parser.error("use >=30 rows, >=3 assets and >=1 repeat")
    if args.worker:
        return measure(args)
    if not args.out:
        parser.error("provide --out FILE")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        command=shlex.join(["python", *sys.argv]),
        shape=[args.rows, args.assets],
        data="synthetic seed 42, rounded Gaussian prices with gaps and ties. Factors use synthetic GBM seed 42.",
        costs="N/A, no portfolio",
        numpy=np.__version__,
        pandas=pd.__version__,
        limits="Fresh process peak RSS includes imports. Two warmups. Operator timings exclude input layout and include host output. Qlib uses local operators and inverted CSRankNorm scaling. Rolling windows align from row 19. Factor pairs include input transfer and host offload. No investment evidence.",
        cases=[],
    )
    devices = list(dict.fromkeys(["cpu", args.device]))
    jobs = [
        (b, k, d, None)
        for k in ("mean", "std", "rank")
        for b in (
            ["pandas", "mlquant", "qlib", "polars"] if args.optional else ["pandas", "mlquant"]
        )
        for d in (devices if b == "mlquant" else ["cpu"])
    ]
    jobs.extend(
        ("mlquant", "factors", d, t) for d in devices for t in (None, min(128, args.assets // 2))
    )
    failed = False
    for backend, kind, device, tile in jobs:
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            backend,
            "--kind",
            kind,
            "--rows",
            str(args.rows),
            "--assets",
            str(args.assets),
            "--repeat",
            str(args.repeat),
            "--device",
            device,
        ]
        if tile:
            cmd += ["--tile", str(tile)]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=dict(
                os.environ,
                POLARS_MAX_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            ),
        )
        if proc.returncode:
            failed = True
            row = dict(
                backend=backend, operation=kind, device=device, tile=tile, error=proc.stderr[-1800:]
            )
        else:
            row = json.loads(proc.stdout.splitlines()[-1])
        report["cases"].append(row)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(backend, kind, device, tile, row.get("median_ms", row.get("error")), flush=True)
    if args.device != "cpu" and not failed:
        report["registry_check"] = registry_check(args.device)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
