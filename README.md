# ml-quant-trading

**PyTorch reference implementation for ML-enhanced multi-factor research and
cross-sectional portfolio optimization with bias correction.**

[![CI](https://github.com/initial-d/ml-quant-trading/actions/workflows/ci.yml/badge.svg)](https://github.com/initial-d/ml-quant-trading/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/initial-d/ml-quant-trading?style=flat&logo=github&label=Stars)](https://github.com/initial-d/ml-quant-trading/stargazers)
[![Release](https://img.shields.io/github/v/release/initial-d/ml-quant-trading?display_name=tag)](https://github.com/initial-d/ml-quant-trading/releases)
[![PyPI](https://img.shields.io/pypi/v/mlquantx.svg)](https://pypi.org/project/mlquantx/)
[![arXiv](https://img.shields.io/badge/arXiv-2507.07107-b31b1b.svg)](https://arxiv.org/abs/2507.07107)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Languages: [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md)

[**Try in Colab**](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/quickstart_colab.ipynb)
· [**Check the evidence**](docs/research_card.md)
· [**Read the paper**](https://initial-d.github.io/ml-quant-trading/paper.html)
· [**Cite this work**](CITATION.cff)

## What happens when you filter a price one day too late?

Consider a three-day mean. A price at the upper limit on day 3 can still change
day 4's factor even if you drop day 3 from the output. Apply the exclusion to
the **input** and the day 4 mean changes from 104 to 101 in this synthetic example.

[![Four-day mask-first example, comparing rolling before and after exclusion](docs/assets/mask-first-preview.png)](https://initial-d.github.io/ml-quant-trading/mask-first-example.html)

[Run the four days in Colab](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/mask_first_colab.ipynb)
· [Check the mask contract](docs/mask_contract.md)
· [Explore costs and blocked sales](https://initial-d.github.io/ml-quant-trading/explorer.html)

The [paper](https://arxiv.org/abs/2507.07107) studies upstream contamination
in A-share factor windows. In this implementation, factor inclusion,
observed prices, forward labels and order permissions answer different questions.
An excluded close may still matter for a held position.

## Quick start

```bash
python -m pip install --upgrade mlquantx
mlquant demo
```

The **synthetic** CPU demo requires no data account. It builds a 500 × 200
panel, computes 213 features, trains a model, constructs weights and writes
`artifacts/small/summary.md` and `summary.json`. Inspect the split, exposure
and costs before comparing any metrics. This checks the pipeline only.

**Upgrading to 0.5.0?** Regenerate linked features, predictions and weights
together. Re-run public validation from 0.4.1 or earlier because next-day
availability could affect today's selection. See the [migration notes](CHANGELOG.md)
and [signal-date protocol](docs/public_data_validation.md#signal-date-availability).

## From the paper to the code

| Research question | Implementation |
|---|---|
| Which observations enter each rolling window? | [Mask-first calculation](https://initial-d.github.io/ml-quant-trading/mask-first-example.html) and [factor handbook](docs/factor_handbook_en.md) |
| How are signals learned? | [MLP, Transformer](src/mlquant/models/nets.py), [sign-aware loss](src/mlquant/models/losses.py) and [augmentation](src/mlquant/training/augment.py) |
| How do predictions become holdings? | [Portfolio optimization](src/mlquant/portfolio/markowitz.py) and [backtest assumptions](docs/backtest_assumptions.md) |
| What can I reproduce? | [Paper guide](docs/reproducing_paper.md), [research card](docs/research_card.md) and [limitations](docs/reality_check.md) |

The original empirical study requires licensed A-share data. Neither the demo
nor the later engineering checks below reproduce its empirical tables.

## Try a factor subset

```python
from mlquant.data import make_panel
from mlquant.features import apply_limit_mask, compute_legacy_set

# Requires the optional data extra and network access.
panel = make_panel(source="akshare", tickers=["600519", "000001"],
                   start="2020-01-01", end="2023-12-31", adjust="qfq")
features, valid, names = compute_legacy_set(
    apply_limit_mask(panel), names=("best_001", "add_015", "old_042")
)
```

Install `python -m pip install 'mlquantx[data]'` for AkShare, Baostock or
yfinance. Providers can revise data, throttle requests or return incomplete
panels. Check the [public-data walkthrough](docs/public_data_mini_reproduction.md)
and [loader assumptions](docs/public_data_validation.md) before interpreting results.
For local inputs, see [Panel](src/mlquant/data/panel.py).

## Experiments beyond the paper

| Evidence | What to inspect |
|---|---|
| [Interactive lab](https://initial-d.github.io/ml-quant-trading/explorer.html) | Change one assumption at a time, with separate public and synthetic examples |
| [20 ETF case study](docs/validation_yfinance_cross_market_5_20261206.md#follow-up-for-issue-22-20-etfs-2026-12-13) | Fixed public universe, three simple baselines, four cost levels, no trained model |
| [Matched controls](docs/benchmarking.md#matched-controls) | Synthetic rolling means, masking order and a blocked sale |
| [Benchmark board](docs/benchmark_board.md) | CPU and GPU measurements with machine-specific qualifications |
| [Validation archive](docs/validation_dashboard.md) | Historical CSI 300 results that predate protocol corrections |

For deeper experiments, compare [walk-forward fitting](docs/model_walk_forward.md),
[daily factor inference](docs/factor_inference.md), [cash accounting](docs/self_financing_backtest.md),
[constrained fills](docs/constrained_backtest.md), [capacity](docs/capital_capacity.md)
and [cost-aware rebalancing](docs/cost_aware_rebalance.md).
[Start Here](docs/start_here.md) covers the optional agent and portfolio-decision interfaces.

This is a research baseline. It provides no broker connection, investment advice
or evidence of deployable alpha.

## Contributing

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
