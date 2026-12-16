# <a name="ml-quant-trading"></a>[![ml-quant-trading — Cross-sectional research with 213 mask-first factors in PyTorch](docs/assets/research-cover.svg)](https://initial-d.github.io/ml-quant-trading/)

<p align="center">
  <a href="https://arxiv.org/abs/2507.07107">Paper</a> ·
  <a href="#engineering-benchmarks">Benchmarks</a> ·
  <a href="https://initial-d.github.io/ml-quant-trading/explorer.html">Lab</a> ·
  <a href="https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/quickstart_colab.ipynb">Colab</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.zh-TW.md">繁體中文</a>
</p>

Trace a signal from the first price in a rolling window to the cost of
rebalancing a portfolio. **ml-quant-trading** implements the mask-first
approach in [Yimin Du’s paper on Chinese A-shares](docs/reproducing_paper.md).

## Quick start

```bash
python -m pip install -U mlquantx
mlquant demo
```

Run the full pipeline on a CPU without an API key. The demo uses 500 dates
and 200 synthetic stocks, reserving the final 200 dates for evaluation.
Find turnover and costs in `artifacts/small/summary.md` and `summary.json`.
The paper uses a separate, licensed A-share panel.

<details>
<summary>Upgrading from 0.4.1 or earlier</summary>

Regenerate features, predictions and weights together. Re-run public
validation after the [0.5.0 fix](https://github.com/initial-d/ml-quant-trading/releases/tag/v0.5.0)
for [next-day availability](docs/public_data_validation.md#signal-date-availability).

</details>

## Engineering benchmarks

Ranking 1,000 assets across 750 synthetic dates took **3.81 ms on the Apple M5 GPU**
with MLQuant. On one CPU thread, Polars took **13.35 ms** and MLQuant took
**23.46 ms**. Polars led the CPU runs on all three operations.

[![Median milliseconds for mean, standard deviation and rank. MLQuant GPU 3.36, 6.54, 3.81. MLQuant CPU 7.17, 12.68, 23.46. Polars 6.98, 9.16, 13.35. pandas 10.44, 15.89, 28.63. Qlib 18.78, 24.73, 96.74.](docs/assets/research-operators.svg)](https://initial-d.github.io/mlquant-lab/#benchmark)

These operator timings exclude input preparation and include returning results
to the CPU. End-to-end costs can change the ordering. With transfers included,
the untiled momentum and volatility pair took 21.60 ms on MPS and 20.43 ms on CPU.
In a separate 213-factor check, eight factors differed by more than 0.0001
in at least one eligible z-score across devices.

[Explore the results](https://initial-d.github.io/mlquant-lab/#benchmark) ·
[Raw samples and environment](https://initial-d.github.io/mlquant-lab/benchmark.json) ·
[Benchmark script](scripts/benchmark_research.py)

<details>
<summary>Method, reproduction command and earlier CPU / CUDA runs</summary>

The [recorded revision](https://github.com/initial-d/ml-quant-trading/tree/a9cdff4922fdff5362130fafe85ab2001775e7fc)
used Python 3.11.18, PyTorch 2.15.0, NumPy 1.26.4, pandas 2.3.3, Polars 2.2.0
and pyqlib 0.9.7 on macOS 26.6.2. Each case ran in a fresh process with two
warmups and five timed calls. The fixture uses float32 inputs with ties and gaps.
Rolling accuracy checks skip the first 19 rows. Qlib ranks are converted back
to percentiles. These synthetic tests have no trading costs or return claims.

```bash
python scripts/benchmark_research.py --optional --device mps --rows 750 --assets 1000 --repeat 5 --out artifacts/research-toolkit/benchmark.json
```

**Earlier experiments with different protocols**

On a single Apple M5 thread, a masked 20-row mean took
a median of 7.57–7.73 ms in PyTorch and 12.55–12.63 ms in pandas on a 750 × 1,000
synthetic panel. Both used the same FP64 inputs, masks and warm-up policy.

[![Apple M5 single-thread CPU timings for three panel sizes, showing both runs](docs/assets/research-cpu.svg)](docs/benchmarking.md#matched-controls)

On an RTX 5060 Laptop GPU with synthetic inputs already in memory, the
[parallel EWMA scan](docs/benchmarking.md#opt-in-cuda-ewma) averaged 0.36 and
0.42 ms across two runs. The sequential recurrence averaged 37.03 and
35.93 ms. It remains the default because the scan can lose precision
through cancellation.

Both comparisons time individual operations on synthetic inputs.
[CPU timings](docs/benchmarking.md#matched-controls) are medians excluding
input generation. The GPU runs use 750 × 1,000 inputs already on the device.

[CPU run 1](docs/benchmarks/controls-20261214-1.json) ·
[CPU run 2](docs/benchmarks/controls-20261214-2.json) ·
[CUDA runs](docs/benchmarks/ewma-20261213.jsonl) ·
[Community benchmarks](docs/benchmark_board.md)

</details>

## Why masking order matters

A stock closes at its upper price limit. Dropping that day’s signal still
leaves the price in tomorrow’s moving average.

Take four synthetic closes of **100, 100, 110 and 102**. If 110 hits the
limit, filtering the output leaves the next three-day mean at **104**.
Masking the input first gives **101**, the mean of 100 and 102.

```math
\bar{x}_{t,i}^{(w)} =
\frac{\sum_{k=0}^{w-1} m_{t-k,i}\,x_{t-k,i}}
     {\sum_{k=0}^{w-1} m_{t-k,i}}
```

The binary mask $m_{t,i}$ selects eligible prices for stock $i$ over $w$ dates.
[`ts_mean`](src/mlquant/features/tensor_factors.py) marks warm-up rows and
empty windows invalid. An excluded close can still value a holding or
complete a return label. Those decisions use [separate masks](docs/mask_contract.md).

[Step through the four days](https://initial-d.github.io/ml-quant-trading/mask-first-example.html)
· [Open in Colab](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/mask_first_colab.ipynb)
· [Run locally](scripts/reproduce_mask_first_example.py)

## From signals to holdings

![Panel fields and masks have shape T × N. Factor inputs produce T × N × 213 features. Historical labels enter training only. Buy and sell permissions enter the constrained backtest separately from target weights.](docs/assets/research-pipeline.svg)

### Factor construction

The engine runs **204 handcrafted factors** and **9 Alpha101 formulas**
on CPU or CUDA. Start with three factors on a synthetic panel.

```python
import mlquant.features as ft
from mlquant.data import make_panel

panel = make_panel(
    n_dates=250, n_stocks=50, seed=42
)
x, valid, _ = ft.compute_legacy_set(
    ft.apply_limit_mask(panel),
    names=(
        "better_001",
        "best_001",
        "old_042",
    ),
)
print(tuple(x.shape))  # (250, 50, 3)
```

Omit `names` to stack all 213 factors with a joint mask. For
[daily IC screening](docs/benchmarking.md#daily-ic-screening),
[`iter_legacy_factors`](docs/benchmarking.md#consume-one-factor-at-a-time)
streams one factor and its own mask at a time.

<details>
<summary>Factor families and handbooks</summary>

| Family | Count | Inputs and ideas |
|---|---:|---|
| `better_*`, `best_*` | 28 + 21 | VWAP deviations and intraday close location |
| `old_*`, `add_*` | 50 + 30 | Rank, correlation and composite signals |
| `stock_*`, `original_*` | 22 + 28 | Price ranges, volume and rolling statistics |
| `extra_*`, `change_*`, `cs_rank_*` | 14 + 5 + 6 | Trading value, short-term changes and breadth |
| [Selected Alpha101](src/mlquant/features/alpha101.py) | 9 | Formulaic factors |

[English handbook](docs/factor_handbook_en.md) · [中文因子手册](docs/factor_handbook.md)

</details>

<details>
<summary>Load your own data</summary>

Start with a [two-asset CSV](scripts/panel_from_csv_example.py) or load a
[tab-separated panel](src/mlquant/data/loaders.py). Install
`python -m pip install 'mlquantx[data]'` for AkShare, Baostock and yfinance.
Check coverage and revisions in the [public-data walkthrough](docs/public_data_mini_reproduction.md).

</details>

### Statistical inference

In a [synthetic audit](docs/audits/factor-inference-20261118/README.md),
**19 of 426 tests** met the 5% threshold. **None** survived
[Benjamini–Yekutieli correction](docs/factor_inference.md).

The audit tested each factor’s mean daily Pearson IC and Spearman RankIC
using Newey–West standard errors at lag 5. A separate
[walk-forward check](docs/audits/factor-walk-forward-20261119/README.md)
used 200 training rows and a one-row gap. No factor qualified in any of
the six folds.

### Forecasts

The demo trains an [MLP](src/mlquant/models/nets.py) with
[Adjusted MSE](src/mlquant/models/losses.py). At $\gamma=0.1$, a prediction with the
wrong sign carries **11×** the weight of one with the right sign at equal
squared error. The Python API also offers a factor-axis
Transformer and [GBM augmentation](src/mlquant/training/augment.py).

[Walk-forward refitting](docs/model_walk_forward.md) trains a fresh model
for each test window. The default gap keeps the last training label
strictly before the first test signal.

### Portfolio construction

The [Markowitz optimizer](src/mlquant/portfolio/markowitz.py) balances
forecast return against risk. Equation 4 of the paper assumes full investment,
long-only positions and a cap on each stock.

```math
\begin{aligned}
\max_{w}\quad & \hat{\mu}_t^\top w - \alpha w^\top \hat{\Sigma}_t w \\
\text{subject to}\quad & \mathbf{1}^\top w=1,\quad 0\le w_i\le w_{\max}
\end{aligned}
```

By default, the optimizer estimates covariance with Ledoit–Wolf shrinkage
and reuses a warm-started CVXPY problem for each universe size.
Vary $\alpha$ to trace the [efficient frontier](src/mlquant/portfolio/frontier.py).

### Trading costs

Even a constant 50/50 target can require trading. When one stock rises
faster than the other, restoring equal weights costs money.

| Accounting mode | How trades enter the backtest |
|---|---|
| `target_difference` · default | Charge for entry and changes in targets. Drift alone incurs no fee. |
| [`self_financing`](docs/self_financing_backtest.md) | Mark holdings, then pay for trades and fees from portfolio value. |
| [`constrained`](docs/constrained_backtest.md) | Check buys and sells separately. A blocked sale releases no cash. |

[Blocked sales](docs/benchmarking.md#blocked-sale) ·
[Partial fills and capacity](docs/capital_capacity.md) ·
[Cost-aware rebalancing](docs/cost_aware_rebalance.md)

## Cost sensitivity across 20 ETFs

With the same target weights across cost scenarios, **both rotation rules
turned negative at 7 bps** in the first Linux run. Equal weight barely
changed because the default accounting omitted rebalancing after drift.

[![Annualized returns at 0, 7, 15 and 30 bps. At 7 bps, equal weight returned 4.80%, momentum −3.58% and Alpha101 mean −11.04%.](docs/assets/research-etf.svg)](https://initial-d.github.io/ml-quant-trading/explorer.html)

The [2021–2024 public-data experiment](docs/validation_yfinance_cross_market_5_20261206.md#follow-up-for-issue-22-20-etfs-2026-12-13)
used a fixed universe from yfinance and three rules without a trained
model. It excluded historical membership changes, taxes and market impact.
Downloads varied across machines. These returns illustrate cost sensitivity only.

[Adjust costs](https://initial-d.github.io/ml-quant-trading/explorer.html)
· [Recalculate in Colab](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/etf_costs.ipynb)
· [English analysis](https://github.com/initial-d/ml-quant-trading/discussions/126)
· [知乎实验解读](https://zhuanlan.zhihu.com/p/2115904434173756007)

## Reproducibility

The [paper guide](docs/reproducing_paper.md) maps each method to its
implementation. The [research card](docs/research_card.md) distinguishes
synthetic checks, public experiments and results that require licensed data.
This project is for research and education only.

<details>
<summary>Audit tools, research agents and saved artifacts</summary>

The [CSI 300 archive](docs/validation_dashboard.md) predates
[protocol corrections](docs/reality_check.md).

- **Check reproducibility.** Compare [Qlib warm-up behavior](docs/benchmarking.md#qlib-warm-up),
  inspect [six pipeline invariants](docs/article_en_six_pipeline_invariants.md)
  or [audit a validation report](docs/public_data_validation.md#auditing-reports).
- **Evaluate a research agent.** Try the [agent benchmark](docs/agent_quant_benchmark_challenge.md)
  or query the [portfolio-decision adapter](docs/systemone_adapter.md) for target
  weights and trading permissions. The adapter sends no orders.
- **Inspect saved artifacts.** Explore the [100,000-row synthetic dataset](https://huggingface.co/datasets/dddyym/ml-quant-trading-synthetic)
  and [213-input MLP checkpoint](https://huggingface.co/dddyym/ml-quant-trading-synthetic-mlp).

</details>

## Contributing

[Pick a first issue](https://github.com/initial-d/ml-quant-trading/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
or [share a reproduction](https://github.com/initial-d/ml-quant-trading/issues/new?template=reproduction_report.yml).
Failed runs and negative results are welcome. Include the
[reproduction details](docs/reproducibility_contract.md).

<details>
<summary>Development setup and tests</summary>

The [0.5.0 CI run](https://github.com/initial-d/ml-quant-trading/actions/runs/49283353131)
covers Python 3.9–3.11, **600+ tests** and a clean wheel installation.
From a [source checkout](docs/start_here.md), run the suite locally.

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

[Contributor guide](CONTRIBUTING.md) · [CI](https://github.com/initial-d/ml-quant-trading/actions/workflows/ci.yml)

</details>

<details>
<summary>Community contributions and independent reviews</summary>

Listed in [Awesome Quant](https://github.com/wilsonfreitas/awesome-quant#factor-analysis).
The [Awesome AI Trading Research review](https://github.com/ohselab/awesome-ai-trading-research/issues/1#issuecomment-5406093265)
rated the paper **A-tier** in its curated list, highlighting the masking
ablation and flagging the short A-share sample and linear cost assumptions.

| Community work | Evidence |
|---|---|
| Data access and reproduction | [ETF example #18](https://github.com/initial-d/ml-quant-trading/pull/18), [Baostock validation #34](https://github.com/initial-d/ml-quant-trading/pull/34), [AkShare loader #42](https://github.com/initial-d/ml-quant-trading/pull/42) |
| Independent CPU measurements | [Apple M4 #59](https://github.com/initial-d/ml-quant-trading/issues/59), [Windows #67](https://github.com/initial-d/ml-quant-trading/issues/67) |
| Implementation and review | [Cost units #47](https://github.com/initial-d/ml-quant-trading/pull/47), [mask regression tests #68](https://github.com/initial-d/ml-quant-trading/pull/68), [CUDA scan #116](https://github.com/initial-d/ml-quant-trading/pull/116) |

[More community work](docs/community.md)

</details>

## Citation

Yimin Du (2025). [*Machine Learning Enhanced Multi-Factor Quantitative Trading:
A Cross-Sectional Portfolio Optimization Approach with Bias Correction*](https://arxiv.org/abs/2507.07107).

<details>
<summary>BibTeX</summary>

```bibtex
@article{du2025mlquant,
  title = {Machine Learning Enhanced
    Multi-Factor Quantitative Trading:
    A Cross-Sectional Portfolio
    Optimization Approach with
    Bias Correction},
  author = {Du, Yimin},
  journal = {arXiv preprint
    arXiv:2507.07107},
  year = {2025},
  doi = {10.48550/arXiv.2507.07107}
}
```

</details>

[Project site](https://initial-d.github.io/ml-quant-trading/) ·
[PyPI](https://pypi.org/project/mlquantx/) ·
[Releases](https://github.com/initial-d/ml-quant-trading/releases) ·
[Citation file](CITATION.cff) ·
[MIT license](LICENSE)
