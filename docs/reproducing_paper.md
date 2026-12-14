# Reproducing the paper

[Du, arXiv:2507.07107v2](https://arxiv.org/pdf/2507.07107v2) reports synthetic
and A-share experiments. You can check the methods below on a CPU. The demo runs
without the paper's licensed Tushare panel or fitted models. Check the inputs and
outputs at each stage before comparing performance.

## Quick reproduction (synthetic)

From the repository root, install the development dependencies and run the
four-day check before starting the full pipeline.

```bash
python -m pip install -e '.[dev]'
python scripts/reproduce_mask_first_example.py
mlquant demo --config configs/small.yaml
```

In the first check, the day 4 mean is **104** when the limit close enters the
window and **101** when the input mask excludes it. This smaller example
illustrates the mechanism in Figure 2 with the current rolling-mean operator.

The demo uses an MLP, a chronological split and 5 bps per unit of turnover.
Inspect `artifacts/small/summary.json` for the final 200 of 500 synthetic
dates. Compare `cost_drag_cumulative` over equal periods. The fields
`ann_return` and `ann_vol` are annualized.

## Paper to code

| Paper v2 | What you can check here |
|---|---|
| §§3.1–3.4, Figure 2, Table 1 | [Price-limit policy](../src/mlquant/features/bias.py), [rolling operators](../src/mlquant/features/tensor_factors.py) and [213 factors](factor_handbook_en.md) |
| §3.5, Tables 4 and 12 | [Adjusted MSE](../src/mlquant/models/losses.py), [factor-axis Transformer](../src/mlquant/models/nets.py) and [GBM sampling](../src/mlquant/training/augment.py) are available separately. The demo trains the MLP without augmentation. |
| §§3.6–3.7, Table 5 | [Markowitz with covariance shrinkage](../src/mlquant/portfolio/markowitz.py) and [fees on target changes](../src/mlquant/backtest/engine.py). The frontier script below sweeps risk aversion on synthetic returns. |
| Tables 3 and 11 | The [mask regression tests](../tests/test_bias.py) check window inputs. Reproducing the paper’s ablations also requires retraining and evaluating each variant. |
| Table 7 | The [repository benchmarks](benchmarking.md) time individual operations with their own hardware and protocols. |

Run the component checks and inspect the synthetic frontier independently.

```bash
python -m pytest tests/test_bias.py tests/test_dataset_masks.py tests/test_losses.py tests/test_augment.py tests/test_markowitz.py
python scripts/plot_frontier.py --config configs/small.yaml
```

## What changes in the current implementation?

- **Sample selection.** Section 3.5.1 uses the same mask at both endpoints.
  The [current CLI](mask_contract.md) checks factor eligibility at the signal
  date and computes the forward label from the original observations.
  A limit close can therefore complete a historical label even when excluded
  from factor windows.
- **Evaluation.** [Purged refitting](model_walk_forward.md),
  [joint IC and RankIC inference](factor_inference.md) and
  [constrained fills](constrained_backtest.md) are separate options.
  Record the split, masks and accounting mode when comparing runs.

## Data needed for a numerical comparison

The [large configuration](../configs/paper.yaml) requests 3,500 dates × 3,000
stocks and CUDA. Both `make paper` and `mlquant demo` run the synthetic
generator. The current [`gen-data` command](../src/mlquant/cli/main.py) ignores
`data.ochlv_path`. Matching the panel size alone does not reproduce Table 2.

Section 4.1 uses Tushare A-shares from 2015–2024, with 2015–2020 for training,
2021 for validation and 2022–2024 for testing. A comparison requires licensed
inputs, matching universe and adjustment rules, the reported model and
augmentation settings, and the same transaction costs and splits.

## How to plug in your own data

Replace the path with a local tab-separated file and use the resulting
`Panel` directly in Python. This example streams the first factor.

```python
from mlquant.data import load_ochlv_csv
from mlquant.features import apply_limit_mask, iter_legacy_factors

panel = load_ochlv_csv("path/to/your/panel.tsv", sep="\t")
panel.assert_consistent()
name, values, valid = next(iter_legacy_factors(apply_limit_mask(panel)))
print(name, values.shape, valid.sum().item())
```

The [loader](../src/mlquant/data/loaders.py) requires `TRADE_DT`,
`S_INFO_WINDCODE` and columns for open, high, low, close, volume and VWAP.
It accepts Wind-style aliases and keeps the first six characters of each
stock code. Check identifier uniqueness and supply price bands where available.
See the [backtest assumptions](backtest_assumptions.md) before comparing results.
