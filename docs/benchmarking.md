# Benchmarking Tensor Factors

This page explains how to benchmark the tensor factor engine on synthetic data. The benchmark is designed to be reproducible without proprietary market data.

## Quick Start

```bash
python -m pip install -e '.[dev]'
python scripts/benchmark_tensor_factors.py \
  --device cpu --n-dates 750 --n-stocks 1000 --window 20 \
  --repeat 10 --warmup 3 --threads 1 --interop-threads 1 --seed 42 \
  --json-out artifacts/benchmark-v1.json
```

This is the canonical cross-platform **protocol v1** CPU command. It writes a
machine-readable report to `artifacts/benchmark-v1.json`. On systems with GNU
Make, `make benchmark` is an equivalent shortcut.

```bash
python scripts/benchmark_tensor_factors.py \
  --device cpu \
  --n-dates 750 \
  --n-stocks 1000 \
  --window 20 \
  --repeat 10 \
  --warmup 3 \
  --threads 1 \
  --interop-threads 1 \
  --seed 42 \
  --json-out artifacts/benchmark-v1.json
```

Protocol v1 fixes the panel, seed, rolling window, repetitions, and PyTorch
thread pools. Submit this CPU result and the generated JSON before optional
variants so reports remain comparable across machines.
The report also captures the checkout commit, dirty state, working directory,
and command arguments when available; check these fields before sharing a run.
Each case in the JSON includes the measured timings in execution order
(`samples_seconds`). Compare these samples across independent invocations to
see whether an isolated slow sample or a shift across the run drives the mean.

## Optional GPU Run

Run the same fixed workload on CUDA separately:

```bash
python scripts/benchmark_tensor_factors.py --device cuda
```

GPU results belong in their own comparison group. Do not interpret a CPU/GPU or
multi-thread/single-thread difference as a controlled hardware ranking.
An explicit `--device cuda` exits with an error if CUDA is unavailable.

## Larger Panel

```bash
python scripts/benchmark_tensor_factors.py \
  --device auto \
  --n-dates 1500 \
  --n-stocks 3000 \
  --window 20 \
  --repeat 10 \
  --warmup 3 \
  --threads 1 \
  --interop-threads 1 \
  --seed 42
```

The script prints a Markdown table with environment details, mean runtime, runtime standard deviation, and peak CUDA memory when available.

## What It Measures

The benchmark covers representative operations:

- `cs_rank(close)`
- rolling `ts_mean`
- rolling `ts_rank`
- rolling `ts_corr`
- `ewma`
- `compute_legacy_set` on a six-factor subset

The goal is to compare factor-engine behavior across machines and devices, not to claim universal throughput. Results depend on PyTorch version, CPU, GPU, CUDA runtime, memory bandwidth, panel shape, factor subset, and mask density.

## Reporting Results

When sharing benchmark results, include:

- commit SHA
- command
- Python version
- PyTorch version
- CPU and GPU model
- CUDA availability, CUDA version, and CUDA device name
- protocol version, thread counts, seed, panel size, window, repeat, and warmup
- whether the run used CPU, CUDA, or both

## Interpreting Results

Small panels may not benefit from GPU execution because transfer overhead and kernel launch overhead dominate runtime. Larger panels and wider universes are more likely to show GPU advantages, especially for rolling operations and multi-factor computation.

Use this benchmark as an engineering diagnostic. It is separate from backtest quality, factor IC, or trading performance.

## Opt-in CUDA EWMA

Protocol v1 and registered factors still use the sequential recurrence.
To compare the primitive directly, call `ewma(close, mask, 0.05, scan=True)`
on a CUDA panel without gradients. CPU inputs, tensors with `requires_grad=True`
and tensors carrying a forward-mode AD tangent use the original recurrence.
Synchronize CUDA before and after timing each call.

The scan combines adjacent blocks at doubling offsets, using two float64
buffers. Masked observations contribute zero but still advance the decay.
For T dates, the scan takes O(log T) stages and O(T log T) work per stock.
Wide panels can be bandwidth limited. The change in summation order can
produce large differences under cancellation. Keep the default when exact
recurrence order or downstream ranks matter.

For example, use a single fully valid FP64 CUDA column
`[1e20, 1, -2.5e19, 1]` with alpha 0.5. The sequential final value was
0.5 while the scan returned 0.0. The latter loses the small terms before
the large positive and negative contributions cancel.

Run `python scripts/benchmark_ewma.py` with the checkout installed to compare
both paths on resident CUDA inputs. The script emits one JSON object per
panel. Each method records mean ms, sample standard deviation in ms,
incremental peak allocated MiB and the ten raw synchronized times in ms,
in that order. The second 750 x 1000 run reverses method order.
See the [original samples](benchmarks/ewma-20261213.jsonl) from
[the comparison in #7](https://github.com/initial-d/ml-quant-trading/issues/7#issuecomment-7670108400)
on Windows 11, RTX 5060 Laptop 8 GB, Python 3.14.6 and PyTorch 2.11.0+cu128
(base `a2aa227` with this scan). Only the 750 x 1000 runs use the standard
synthetic close panel. Other sizes use normal random values with 15% masking
probability. These measurements cover the primitive only.

## Opt-in linear-memory moments

The factor APIs and feature CLI can select centred FP64 block mean/std/
cov/corr on CPU or CUDA. Other primitives retain their existing implementations.

```python
from mlquant.features import compute_legacy_set
factors, mask, names = compute_legacy_set(panel, rolling_backend="linear")
```

```bash
mlquant features --config configs/small.yaml --rolling-backend linear
python scripts/benchmark_factor_backends.py \
  --n-dates 500 --n-stocks 200 --warmup 2 --repeat 5 --seed 42 \
  --json-out artifacts/factor-backends.json
```

The config key `rolling_backend: linear` also applies to `mlquant demo`; an
explicit feature CLI option overrides it. `features.pt` records the selection.
Both factor-set APIs default to `unfold` even inside an outer scope. For direct
primitive or registry calls, use `with using_rolling_backend("linear"):` from
`mlquant.features`; scopes restore on exceptions and remain local to threads/
async contexts.

**This is a numerical choice, not a bit-identical acceleration.** Linear moments
exclude nonfinite observations, clamp correlations and use FP64 accumulation.
Constant-window correlations and near-ties can therefore change downstream
ranks materially. Disjoint block prefixes/suffixes avoid subtracting cumulative
statistics across the entire history, including large past outliers; extreme
within-window dynamic ranges still require a direct FP64 reference.
MPS lacks FP64 and is rejected. Compare factor values, masks and ranks before
changing a research experiment's backend. The full-engine benchmark reports
all 213 factors' own masks and value errors, sampled rank differences, and a
sampled independent FP64 oracle for correlations of discrete rank inputs. Its
fresh-process timings and RSS snapshots precede saving and diagnostics; neither
kernel speedups nor this synthetic benchmark establish predictive quality.

## Consume one factor at a time

For per-factor screening, IC with your own labels, or incremental storage, avoid
retaining the full `[T,N,213]` output:

```python
import torch
from mlquant.features import iter_legacy_factors
with torch.no_grad():
    for name, values, mask in iter_legacy_factors(panel):
        # Compute/store this factor, then discard it before requesting the next.
        print(name, values.shape)
```

Values, names and masks follow `compute_legacy_set`, including optional
`neutralize`, `names`, and `rolling_backend`. Backend scopes end before each
yield. Keep the panel and registry fixed and do not mutate returned masks.
Retaining all outputs or autograd graphs defeats bounded consumption; a trainer
requiring every feature dimension still needs an appropriate materialization.
Run `scripts/benchmark_factor_streaming.py --json-out artifacts/streaming.json`
for a fresh-process full-213-factor mean/RMS screening comparison.

## Daily IC screening

`python scripts/eval_factor_ic.py --config configs/small.yaml --json-out artifacts/daily-ic.json`
streams all 213 factors on a synthetic panel, with limit masking before factor
construction. Repeat `--factor NAME` to select a subset. The API
`mlquant.backtest.daily_factor_ic(values, targets, factor_mask, label_mask)`
calculates Pearson IC and average-tie Spearman RankIC across assets on each date.
It excludes nonfinite pairs before ranking; undersized or constant cross-sections
are missing dates rather than zero IC. FP64 reductions run on CPU/CUDA.

The script uses adjacent, available, finite positive raw closes for labels;
future label availability is only evaluation eligibility. It never enters the
factor panel's mask. Summaries weight each valid date equally, report pair counts
and retain the entire daily series. IC IR is mean / sample standard deviation,
unannualized, without correcting temporal dependence. No factor selection or
test holdout is performed; full-sample synthetic IC is diagnostic, not alpha.
The earlier script pooled stock-days and applied limit masking after factor
computation, so old results from that script have different semantics.

To add inference to a saved daily report without recomputing factors:

```bash
mlquant factor-inference --input-report artifacts/daily-ic.json \
  --json-out artifacts/factor-inference.json
```

This adds calendar-aware Newey–West standard errors, pointwise intervals and
one multiple-testing family across all supplied IC/RankIC series. BY is the
default; missing and untestable dates/tests remain inspectable. See the
[API and assumptions](factor_inference.md) and the
[complete 213-factor synthetic audit](audits/factor-inference-20261118/README.md).
Inference remains separate from held-out selection and portfolio returns.

## Matched controls

These **synthetic engineering checks** use one rolling primitive and a
three-date account. They do not reproduce the paper's GPU comparison, full
factor pipeline, A-share data or performance estimates. No market data is read.

In an isolated Python 3.11 environment with the project dependencies installed,
add the optional comparator. Run twice in separate processes from the checkout.

```bash
python -m pip install pyqlib==0.9.7 pandas==2.3.3
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/compare_research.py --qlib
```

Without `--qlib`, the other three checks need only the base dependencies.
Add `--polars` to compare the same rolling mean with Polars (`python -m pip install polars`).
It uses the inputs above, sets masked cells to null, requires a full 20-row window and
one valid value, asserts identical availability and an absolute error of at most 1e-10 on
available cells, and records the Polars version. Timing is not measured.
[First run](benchmarks/controls-20261214-1.json) and
[repeat](benchmarks/controls-20261214-2.json) used clean commit
`1d3298c7c366a08cad2101fb28e2158918ccfb8f`, macOS 26.6.2 arm64, Apple M5,
CPU only, CUDA unavailable, Python 3.11.18, PyTorch 2.15.0, NumPy 2.4.6.
Costs and slippage are zero. Both files include raw samples.

### One rolling mean

Generate FP64 inputs with seed 42, 5% random missingness and an additional
3% exclusion probability. Force an empty initial window in column one.
Both implementations start with resident values and masks, apply the mask,
require 20 calendar rows and at least one included value, and return NumPy
arrays with NaNs. Compare empty cells and values before timing. Maximum
absolute difference was below 6e-14. Alternate method order, discard two
warm-ups per method and retain ten samples each. Median milliseconds follow.

| Dates × assets | pandas run 1 / 2 | PyTorch run 1 / 2 | Changed by exclusion order / eligible |
|---|---:|---:|---:|
| 250 × 50 | 0.617 / 0.523 | 0.106 / 0.092 | 4,415 / 10,627 |
| 750 × 200 | 3.060 / 2.637 | 1.264 / 1.011 | 57,446 / 134,808 |
| 750 × 1,000 | 12.551 / 12.631 | 7.572 / 7.728 | 283,280 / 674,070 |

The final column compares input exclusion to filtering only the current output
after rolling over observed prices. Count absolute differences above 1e-10
on shared eligible cells. These random exclusions are not a market frequency
estimate. Timings include masking and output conversion, exclude data creation,
and depend on hardware, libraries and system load. This is separate from protocol v1.

### Qlib warm-up

On [100, 100, missing, 102, 99, 104], Qlib's three-row Mean operator emits
100 on both initial dates. mlquant marks both unavailable. From date three
the outputs agree within 1e-10 (100, 101, 100.5, 101⅔). The test invokes
the pinned internal Qlib operator with an in-memory column, bypassing provider
history and caches. It tests neither framework's end-to-end data alignment.

### Blocked sale

Start fully invested in A. At flat prices switch to B. On the next date
A returns −10% and B +10%. Complete fills produce a terminal 1.10 per unit
invested. Blocking the switch-date sale leaves no cash to buy B and produces
0.90. Both cash ledgers mark old positions before trading. The returns are
chosen to expose the accounting difference and carry no predictive information.
