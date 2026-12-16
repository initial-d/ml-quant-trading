"""Offline, single-command studies with isolated output directories."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import platform
import shlex
import subprocess
import sys

import click
import torch

from ..data.synthetic import SyntheticConfig, make_synthetic_panel
from ..diagnostics import run_study
from ..research import DEFAULT, read_csv
from ..study_report import render


def environment(device):
    checkout = Path(__file__).resolve().parent.parent.parent.parent
    commit = "unavailable"
    if (checkout / ".git").exists():
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
            ).strip()
            if subprocess.check_output(["git", "status", "--porcelain"], cwd=checkout):
                commit += "-dirty"
        except (OSError, subprocess.CalledProcessError):
            commit = "unavailable"
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return dict(
        commit=commit,
        python=platform.python_version(),
        torch=str(torch.__version__),
        os=platform.platform(),
        cpu=cpu,
        threads=torch.get_num_threads(),
        gpu=torch.cuda.get_device_name()
        if device == "cuda"
        else ("Apple MPS" if device == "mps" else "unused"),
    )


def study_command(train):
    @click.command(
        "research" if train else "audit",
        help=(
            "Fit purged walk-forward MLPs and backtest long-only Markowitz targets."
            if train
            else "Check feature causality, mask sensitivity, IC inference and equal-weight accounting."
        )
        + " Offline. Outputs a local interactive report and JSON. Use a fresh directory.",
    )
    @click.option(
        "--data",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        help="CSV/TSV with date,ticker,open,high,low,close,volume,vwap. Optional limit_up and limit_down.",
    )
    @click.option(
        "--synthetic", is_flag=True, help="Use a seeded synthetic fixture instead of --data."
    )
    @click.option(
        "--factor",
        multiple=True,
        help="Repeat for a fixed list. Defaults to 20-row momentum and volatility.",
    )
    @click.option(
        "--device",
        type=click.Choice(["cpu", "cuda", "mps"]),
        default="cpu",
        help="Feature device. MPS uses CPU for FP64 EWMA. Training, IC and portfolio run on CPU.",
    )
    @click.option(
        "--block-size",
        type=click.IntRange(1),
        default=256,
        help="Asset tile width for momentum and volatility.",
    )
    @click.option(
        "--limit-pct",
        type=float,
        default=0.098,
        show_default=True,
        help="Absolute return proxy when price bands are absent.",
    )
    @click.option(
        "--costs-bps",
        type=click.FloatRange(0, 10000, max_open=True),
        default=5.0,
        show_default=True,
    )
    @click.option("--output-dir", type=click.Path(file_okay=False, path_type=Path))
    def command(
        data, synthetic, factor, device, block_size, limit_pct, costs_bps, output_dir, **kwargs
    ):
        import math
        import tempfile

        if synthetic == bool(data):
            raise click.UsageError("choose exactly one of --data or --synthetic")
        if not math.isfinite(costs_bps):
            raise click.BadParameter("costs must be finite")
        if device == "cuda" and not torch.cuda.is_available():
            raise click.ClickException("CUDA unavailable")
        if device == "mps" and not torch.backends.mps.is_available():
            raise click.ClickException("MPS unavailable")
        if output_dir and output_dir.exists() and any(output_dir.iterdir()):
            raise click.ClickException("output directory must be empty")
        opts = dict(
            names=factor or DEFAULT,
            device=device,
            block_size=block_size,
            limit_pct=limit_pct,
            offload=True,
        )
        try:
            if synthetic:
                config = SyntheticConfig(
                    n_dates=160, n_stocks=40, annual_vol=0.60, halt_prob=0.02, seed=42
                )
                panel = make_synthetic_panel(config)
                source = dict(category="synthetic", generator=asdict(config))
            else:
                with data.open("rb") as stream:
                    digest = hashlib.sha256()
                    for part in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(part)
                panel = read_csv(data)
                source = dict(category="user CSV", sha256=digest.hexdigest())
            env = environment(device)
            if output_dir is None:
                Path("artifacts").mkdir(exist_ok=True)
                output_dir = Path(tempfile.mkdtemp(prefix=command.name + "-", dir="artifacts"))
            output_dir.mkdir(exist_ok=True, parents=True)
            result = run_study(
                panel, opts, costs_bps, train=train, root=output_dir / "checkpoints", **kwargs
            )
            result.update(source=source, environment=env)
            # Rebuild a portable invocation without interpreter or checkout paths.
            args = [
                "mlquant",
                command.name,
                *(["--synthetic"] if synthetic else ["--data", str(data)]),
            ]
            for key, value in dict(
                device=device,
                block_size=block_size,
                limit_pct=limit_pct,
                costs_bps=costs_bps,
                **kwargs,
            ).items():
                if value is not None:
                    args.extend(["--" + key.replace("_", "-"), str(value)])
            for name in factor:
                args.extend(["--factor", name])
            args.extend(["--output-dir", str(output_dir)])
            result["command"] = shlex.join(args)
            payload = json.dumps(result, allow_nan=False, indent=2)
            (output_dir / "report.json").write_text(payload + "\n", encoding="utf-8")
            (output_dir / "index.html").write_text(render(result), encoding="utf-8")
        except (ValueError, RuntimeError, OSError) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"{source['category']} | {result['portfolio']} | {output_dir / 'index.html'}")

    if train:
        command = click.option(
            "--top-k",
            type=click.IntRange(1),
            help="Reserve the first third for absolute mean RankIC screening before training.",
        )(command)
        for opt, default in (("epochs", 3), ("train-dates", None), ("test-dates", 30)):
            command = click.option(
                "--" + opt, type=click.IntRange(1), default=default, show_default=True
            )(command)
    return command
