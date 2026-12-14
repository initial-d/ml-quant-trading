# ml-quant-trading

[![ml-quant-trading — 213 mask-aware PyTorch factors for cross-sectional portfolio optimization](docs/assets/research-cover.svg)](https://initial-d.github.io/ml-quant-trading/)

[![CI](https://github.com/initial-d/ml-quant-trading/actions/workflows/ci.yml/badge.svg)](https://github.com/initial-d/ml-quant-trading/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/initial-d/ml-quant-trading?style=flat&logo=github&label=Stars)](https://github.com/initial-d/ml-quant-trading/stargazers)
[![Release](https://img.shields.io/github/v/release/initial-d/ml-quant-trading?display_name=tag)](https://github.com/initial-d/ml-quant-trading/releases)
[![PyPI](https://img.shields.io/pypi/v/mlquantx.svg)](https://pypi.org/project/mlquantx/)
[![arXiv](https://img.shields.io/badge/arXiv-2507.07107-b31b1b.svg)](https://arxiv.org/abs/2507.07107)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md)

**Mask-first factor research and cross-sectional portfolio optimization in PyTorch.**

In Chinese A-shares, dropping a limit-day signal can still leave the closing
price in tomorrow’s rolling window. [Yimin Du’s paper](https://arxiv.org/abs/2507.07107)
filters inputs before rolling. Trace **213 factors** from price observations
through forecasts, portfolio weights and trading costs.

[**Run in Colab**](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/quickstart_colab.ipynb)
· [**Try the interactive lab**](https://initial-d.github.io/ml-quant-trading/explorer.html)
· [**Read the paper**](https://initial-d.github.io/ml-quant-trading/paper.html)
· [**Paper to code**](docs/reproducing_paper.md)
· [**Cite**](CITATION.cff)

## Quick start

```bash
python -m pip install --upgrade mlquantx
mlquant demo
```

The CPU demo trains an MLP on a [synthetic panel](docs/research_card.md)
of **500 dates × 200 stocks** and evaluates the final 200 dates. No API key
is required. Inspect turnover and costs in `artifacts/small/summary.md`
or use `artifacts/small/summary.json`. The demo excludes the paper’s
licensed A-share panel.

**Upgrading from 0.4.1 or earlier?** Regenerate features, predictions and
weights together. Re-run public validation after the
[0.5.0 fix](https://github.com/initial-d/ml-quant-trading/releases/tag/v0.5.0)
for [next-day availability](docs/public_data_validation.md#signal-date-availability).

## Why masking order matters

Take four synthetic closes **100, 100, 110, 102**. Day 3 hits the upper price limit.
Hiding day 3’s output leaves day 4’s three-day mean at **104**. Excluding
110 from the inputs gives **101**, the mean of 100 and 102.

```math
\bar{x}_{t,i}^{(w)} =
\frac{\sum_{k=0}^{w-1} m_{t-k,i}\,x_{t-k,i}}
     {\sum_{k=0}^{w-1} m_{t-k,i}}
\qquad m_{t,i}\in\{0,1\}
```

The mask $m_{t,i}$ selects eligible prices for asset $i$ over $w$ dates.
[`ts_mean`](src/mlquant/features/tensor_factors.py) marks a window invalid
during warm-up or when the denominator is zero. The same observed close
can still price a holding or complete a historical return label.

[![Day 4 rolling mean with the limit close included (104) or excluded (101)](docs/assets/mask-first-preview.png)](https://initial-d.github.io/ml-quant-trading/mask-first-example.html)

[Run in Colab](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/mask_first_colab.ipynb)
· [Reproduce locally](scripts/reproduce_mask_first_example.py)
· [Check the mask contract](docs/mask_contract.md)

## From signals to holdings

![Panel fields and masks have shape T × N. Factor inputs produce T × N × 213 features. Historical labels enter training only. Buy and sell permissions enter the constrained backtest separately from target weights.](docs/assets/research-pipeline.svg)

### Which factors survive multiple testing?

A [synthetic screening audit](docs/audits/factor-inference-20261118/README.md) tested
mean daily Pearson IC and Spearman RankIC for each of 213 factors. Using
Newey–West standard errors at lag 5, **19 of 426 tests** met the 5% threshold.
**Zero** passed after [Benjamini–Yekutieli correction](docs/factor_inference.md)
across all 426 tests.

A [walk-forward check](docs/audits/factor-walk-forward-20261119/README.md)
repeated selection on 200-row training windows with a one-row purge.
No factor qualified in any of the six folds.

### What information reaches the model?

The demo uses an [MLP](src/mlquant/models/nets.py) with [Adjusted MSE](src/mlquant/models/losses.py).
At $\gamma=0.1$, opposite-sign predictions carry **11×** the weight of
same-sign predictions at equal squared error. The Python API also provides
a Transformer that attends across factors and [GBM augmentation](src/mlquant/training/augment.py).

[Walk-forward refitting](docs/model_walk_forward.md) trains a fresh MLP for
each test window. With the default one-row gap, the last training label
ends before the first test signal.

### Can the portfolio reach its target?

Equation 4 in the paper trades off forecast return and risk for a fully
invested, long-only portfolio with a per-stock cap.

```math
\begin{aligned}
\max_{w}\quad & \hat{\mu}_t^\top w - \alpha w^\top \hat{\Sigma}_t w \\
\text{subject to}\quad & \mathbf{1}^\top w=1,\quad 0\le w_i\le w_{\max}
\end{aligned}
```

The [Markowitz optimizer](src/mlquant/portfolio/markowitz.py) uses Ledoit–Wolf shrinkage
by default. It factors the covariance matrix and reuses a warm-started CVXPY
problem for each universe size. Vary risk aversion $\alpha$ to trace the
[efficient frontier](src/mlquant/portfolio/frontier.py).

| Accounting mode | What happens after a price move? |
|---|---|
| `target_difference` (demo) | Fees apply at entry and to changes in target weights. Constant targets incur no further fees. |
| [`self_financing`](docs/self_financing_backtest.md) | Mark holdings, then fund trades and fees from portfolio value. Restoring 50/50 after drift can cost money. |
| [`constrained`](docs/constrained_backtest.md) | Enforce separate buy and sell permissions. A blocked sale leaves the holding in place and yields no cash for replacement buys. |

[Replay a blocked sale](docs/benchmarking.md#blocked-sale)
· [Inspect partial fills and capacity](docs/capital_capacity.md)
· [Compare cost-aware rebalancing](docs/cost_aware_rebalance.md)

## Work with the factor library

The CPU/CUDA engine supports 204 handcrafted factors and 9 Alpha101 formulas.

```python
from mlquant.data import make_panel
from mlquant.features import apply_limit_mask, compute_legacy_set

panel = make_panel(source="synthetic", n_dates=250, n_stocks=50, seed=42)
features, valid, names = compute_legacy_set(
    apply_limit_mask(panel),
    names=("better_001", "best_001", "old_042"),
)
print(features.shape, valid.shape)
# torch.Size([250, 50, 3]) torch.Size([250, 50])
```

Omit `names` to stack all 213 features with a joint validity mask. For
[daily IC screening](docs/benchmarking.md#daily-ic-screening), stream individual
values and masks with [`iter_legacy_factors`](docs/benchmarking.md#consume-one-factor-at-a-time).

<details>
<summary><strong>Explore all 213 features by family</strong></summary>

| Family | Count | Inputs and ideas |
|---|---:|---|
| `better_*`, `best_*` | 28 + 21 | VWAP deviations and intraday close location |
| `old_*`, `add_*` | 50 + 30 | Rank, correlation and composite signals |
| `stock_*`, `original_*` | 22 + 28 | Price ranges, volume and rolling statistics |
| `extra_*`, `change_*`, `cs_rank_*` | 14 + 5 + 6 | Trading value, short-term changes and breadth |
| [Selected Alpha101](src/mlquant/features/alpha101.py) | 9 | Formulaic factors |

[English handbook](docs/factor_handbook_en.md) · [中文因子手册](docs/factor_handbook.md)

</details>

**Bring your own data.** Load a [local tab-separated file](src/mlquant/data/loaders.py)
or install `python -m pip install 'mlquantx[data]'` for AkShare, Baostock
and yfinance. Check coverage and provider revisions in the
[public-data walkthrough](docs/public_data_mini_reproduction.md).

## Engineering benchmarks

### One rolling mean on CPU

On the 750 × 1,000 panel, the masked 20-row mean took **7.57–7.73 ms in
PyTorch** and **12.55–12.63 ms in pandas** across two runs. Both paths used
the same synthetic FP64 inputs, masks and warm-up policy.

[![Apple M5 single-thread CPU timings for three panel sizes, showing both runs](docs/assets/research-cpu.svg)](docs/benchmarking.md#matched-controls)

These are median call times on one Apple M5. They cover a single operation,
exclude input generation and say nothing about portfolio returns.
[Protocol and environment](docs/benchmarking.md#matched-controls) ·
[Raw run 1](docs/benchmarks/controls-20261214-1.json) ·
[Raw run 2](docs/benchmarks/controls-20261214-2.json)

### CUDA and numerical trade-offs

On an RTX 5060 Laptop GPU, two 750 × 1,000 synthetic EWMA runs averaged
**0.36 and 0.42 ms** with the opt-in parallel scan versus **37.03 and
35.93 ms** with the sequential recurrence. These timings cover one primitive
on GPU-resident inputs. The scan changes summation order and can lose
precision under cancellation. The sequential path remains the default.

[CUDA method and counterexample](docs/benchmarking.md#opt-in-cuda-ewma) ·
[Raw timings](docs/benchmarks/ewma-20261213.jsonl) · [Community benchmark board](docs/benchmark_board.md)

## Public-data experiment · 20 ETFs

What happens if you keep every target weight fixed and change only the
trading cost? In the first Linux run, **both rotation rules turned negative
at 7 bps**. Equal weight barely changed because the engine charged target
changes and omitted the trades needed to correct drift.

[![Annualized returns at 0, 7, 15 and 30 bps. At 7 bps, equal weight returned 4.80%, momentum −3.58% and Alpha101 mean −11.04%.](docs/assets/research-etf.svg)](https://initial-d.github.io/ml-quant-trading/explorer.html)

This 2021–2024 yfinance example uses a fixed universe, three simple rules
and no trained model. It omits historical membership, taxes and market impact.
Refetches differed across machines. The figures illustrate cost sensitivity
and do not establish future returns or reproduce the paper’s A-share results.

[Change the cost](https://initial-d.github.io/ml-quant-trading/explorer.html)
· [Recalculate in Colab](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/etf_costs.ipynb)
· [Commands and limitations](docs/validation_yfinance_cross_market_5_20261206.md#follow-up-for-issue-22-20-etfs-2026-12-13)
· [English analysis](https://github.com/initial-d/ml-quant-trading/discussions/126)
· [知乎实验解读](https://zhuanlan.zhihu.com/p/2115904434173756007)

## Extend or audit an experiment

- **Check reproducibility.** Compare [Qlib warm-up behavior](docs/benchmarking.md#qlib-warm-up),
  inspect [six pipeline invariants](docs/article_en_six_pipeline_invariants.md)
  or [audit a validation report](docs/public_data_validation.md#auditing-reports).
- **Evaluate a research agent.** Try the [agent benchmark](docs/agent_quant_benchmark_challenge.md)
  or query the [portfolio-decision adapter](docs/systemone_adapter.md) for target
  weights and trading permissions. The adapter sends no orders.
- **Inspect saved artifacts.** Explore the [100,000-row synthetic dataset](https://huggingface.co/datasets/dddyym/ml-quant-trading-synthetic)
  and [213-input MLP checkpoint](https://huggingface.co/dddyym/ml-quant-trading-synthetic-mlp).

The [CSI 300 archive](docs/validation_dashboard.md) predates protocol
corrections. Read the [limitations](docs/reality_check.md) before comparing
historical results. This project supports research and education only.

## Community and recognition

Listed in [Awesome Quant](https://github.com/wilsonfreitas/awesome-quant#factor-analysis).
The [Awesome AI Trading Research review](https://github.com/ohselab/awesome-ai-trading-research/issues/1#issuecomment-5406093265)
rated the paper **A-tier** in its curated list, highlighting the masking
ablation and flagging the short A-share sample and linear cost assumptions.

| Community work | Evidence |
|---|---|
| Data access and reproduction | [ETF example #18](https://github.com/initial-d/ml-quant-trading/pull/18), [Baostock validation #34](https://github.com/initial-d/ml-quant-trading/pull/34), [AkShare loader #42](https://github.com/initial-d/ml-quant-trading/pull/42) |
| Independent CPU measurements | [Apple M4 #59](https://github.com/initial-d/ml-quant-trading/issues/59), [Windows #67](https://github.com/initial-d/ml-quant-trading/issues/67) |
| Implementation and review | [Cost units #47](https://github.com/initial-d/ml-quant-trading/pull/47), [mask regression tests #68](https://github.com/initial-d/ml-quant-trading/pull/68), [CUDA scan #116](https://github.com/initial-d/ml-quant-trading/pull/116) |

## Contributing

The [0.5.0 CI run](https://github.com/initial-d/ml-quant-trading/actions/runs/49283353131)
covers Python 3.9–3.11, **600+ tests** and a clean wheel installation.
Start with the [setup guide](docs/start_here.md) or run the suite locally.

```bash
git clone https://github.com/initial-d/ml-quant-trading.git
cd ml-quant-trading
python -m pip install -e '.[dev]'
python -m pytest
```

[Pick a first issue](https://github.com/initial-d/ml-quant-trading/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
or [share a reproduction](https://github.com/initial-d/ml-quant-trading/issues/new?template=reproduction_report.yml).
Failures and negative results are welcome. Include the [reproduction details](docs/reproducibility_contract.md).
See [community contributions](docs/community.md) and [contributor guide](CONTRIBUTING.md).

## Citation

Please cite the paper when using its mask-first approach to rolling factors.

```bibtex
@article{du2025mlquant,
  title  = {Machine Learning Enhanced Multi-Factor Quantitative Trading:
            A Cross-Sectional Portfolio Optimization Approach with Bias Correction},
  author = {Du, Yimin},
  journal= {arXiv preprint arXiv:2507.07107},
  year   = {2025},
  doi    = {10.48550/arXiv.2507.07107},
  url    = {https://arxiv.org/abs/2507.07107}
}
```

## License

MIT. See [LICENSE](LICENSE).
