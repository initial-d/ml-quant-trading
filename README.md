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

**A PyTorch reference implementation of [Machine Learning Enhanced Multi-Factor Quantitative Trading](https://arxiv.org/abs/2507.07107) by Yimin Du.**
Follow a signal from its first rolling window to a portfolio’s realized costs.
Inspect which prices entered the factor, which dates trained the model and
which trades the backtest assumed could fill.

[**Run in Colab**](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/quickstart_colab.ipynb)
· [**Try the interactive lab**](https://initial-d.github.io/ml-quant-trading/explorer.html)
· [**Read the paper**](https://initial-d.github.io/ml-quant-trading/paper.html)
· [**Cite this work**](CITATION.cff)

## Research highlights

The paper asks how Chinese A-share price limits affect cross-sectional signals.
A limit-day close can remain inside a rolling mean, correlation or rank long
after the day itself has been filtered out. The implementation makes that
choice explicit at the start of the pipeline.

| Method | What you can inspect |
|---|---|
| [Mask-first bias correction](docs/mask_contract.md) | Apply a price-limit policy **before** rolling. Keep observed prices, factor eligibility, labels and trade permissions separate. |
| [213 tensor factors](docs/factor_handbook_en.md) | Compute 204 handcrafted features and 9 selected Alpha101 formulas on CPU or CUDA. Stream one factor at a time or keep the full tensor. |
| [Sign-aware loss](src/mlquant/models/losses.py) | With the default γ = 0.1, Adjusted MSE gives opposite-sign predictions **11×** the weight of same-sign predictions at equal squared error. |
| [GBM augmentation](src/mlquant/training/augment.py) | Generate synthetic return paths using estimated drift and volatility. Inspect the sampling assumptions directly. |
| [Portfolio optimization](src/mlquant/portfolio/markowitz.py) | Turn predicted returns and covariance estimates into long-only weights. Vary risk aversion and inspect the [efficient frontier](src/mlquant/portfolio/frontier.py). |

The paper’s empirical results depend on licensed A-share data. The open
examples below exercise the methods on synthetic or public inputs.
See [what can be reproduced](docs/reproducing_paper.md) and the [research card](docs/research_card.md).

## Quick start

```bash
python -m pip install --upgrade mlquantx
mlquant demo
```

The demo runs on a CPU with **no market-data account or API key**. It builds a
synthetic panel of 500 dates × 200 stocks, computes 213 features, trains a model
and evaluates a portfolio on a chronological holdout.

| Open this file | Look for |
|---|---|
| `artifacts/small/summary.md` | Backtest summary, turnover and costs |
| `artifacts/small/summary.json` | Machine-readable metrics for comparing runs |

**Upgrading from 0.4.1 or earlier?** Regenerate linked features, predictions
and weights together. Re-run public validation because next-day availability
could previously influence today's selection. See the [0.5.0 release](https://github.com/initial-d/ml-quant-trading/releases/tag/v0.5.0)
and [signal-date protocol](docs/public_data_validation.md#signal-date-availability).

## How the pipeline fits together

![Observed prices feed masked factors, then models, portfolio construction and historical accounting. Labels enter training separately.](docs/assets/research-pipeline.svg)

The [MLP and Transformer](src/mlquant/models/nets.py) can learn from
cross-sections scored by regression, IC or RankIC losses. With
[walk-forward refitting](docs/model_walk_forward.md), each model trains on
earlier dates. A purge gap can separate training labels from validation dates.

A **target weight** records what the optimizer wants to hold. The backtest
decides what actually changes hands. If a sale is blocked, the constrained
ledger keeps the position and cannot spend the missing proceeds.

| Question | Where to look |
|---|---|
| Can I pay fees without borrowing cash? | [Self-financing accounting](docs/self_financing_backtest.md) |
| What happens during a halt or at a price limit? | [Directional buy and sell constraints](docs/constrained_backtest.md) |
| When is a small adjustment too expensive? | [Cost-aware rebalancing](docs/cost_aware_rebalance.md) |
| What changes as the portfolio grows? | [Capacity, fill ratios and exposure](docs/capital_capacity.md) |

## Why masking order matters

Take four synthetic closes of **100, 100, 110 and 102**. Under a policy that
excludes the third close, both methods hide day 3’s output. Only one method
also removes 110 from the next three-day window.

[![Four-day mask-first example, comparing rolling before and after exclusion](docs/assets/mask-first-preview.png)](https://initial-d.github.io/ml-quant-trading/mask-first-example.html)

[Run the four days in Colab](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/mask_first_colab.ipynb)
· [Check the mask contract](docs/mask_contract.md)
· [Explore costs and blocked sales](https://initial-d.github.io/ml-quant-trading/explorer.html)

This rule governs factor inputs. The same observed close may still be a
valid endpoint for a return label or a mark for an existing position.

## Work with the factor library

Try three factors on a repeatable panel before connecting a data source.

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

Omit `names` to compute the full set. For per-factor masks and lower peak
storage, use [`iter_legacy_factors`](docs/benchmarking.md#consume-one-factor-at-a-time).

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

- **Screen factors.** Compute [daily IC and RankIC](docs/benchmarking.md#daily-ic-screening),
  then estimate [Newey–West uncertainty and multiple-testing corrections](docs/factor_inference.md).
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

If you write about A-share factor pipelines, cite the mask-first treatment of
non-tradable limit-move observations and rolling-window contamination:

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
