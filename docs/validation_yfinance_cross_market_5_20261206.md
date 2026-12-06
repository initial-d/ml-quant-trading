# yfinance Cross-Market Smoke Test - 5 US ETFs - 2026-12-06

> **Units note.** `cost_drag_cumulative` in the tables below is *cumulative over
> the run*, not annualised. See [the metric glossary](public_data_validation.md#metric-glossary).

This report records one run of the `cross-market-5` smoke preset for
[issue #65](https://github.com/initial-d/ml-quant-trading/issues/65). It is a
cross-market plumbing and data-availability check, **not** a claim that US ETFs
are easier or harder than A-shares, not a market ranking, and not investment
evidence. The A-share reports on the [validation dashboard](validation_dashboard.md)
are referenced only as a scope check: they use a different universe, a
different provider, and predate the v0.4.1 availability fix.

## Predeclared Scope

Declared before the run and not tuned afterwards.

| Item | Value |
|---|---|
| Source | `yfinance` 1.8.0 (public, unauthenticated, rate-limited) |
| Universe | `SPY`, `QQQ`, `TLT`, `GLD`, `AGG` (`--preset cross-market-5`) |
| Date request | 2021-01-01 to 2025-01-01 |
| Returned panel | 2021-01-04 to 2024-12-31, 1005 dates x 5 instruments |
| Tradable ratio | 1.0000 (no missing or partial-data instruments) |
| Costs + slippage | 5.00 + 2.00 bps = 7 bps effective, grid 0 / 7 / 15 / 30 bps |
| Models | `equal_weight`, `momentum_20`, `alpha101_mean` |
| Walk-forward train/test/step | 504 / 63 / 63 days |
| Bootstrap | 50 samples, 20-day moving blocks, 95% interval |
| Failure modes | HTTP 429, empty or partial panels, or a failed report audit mean the run is reported as a blocker, not as a result |

## Command

```bash
python scripts/public_data_validation.py \
  --source yfinance \
  --preset cross-market-5 \
  --start 2021-01-01 \
  --end 2025-01-01 \
  --models equal_weight,momentum_20,alpha101_mean \
  --epochs 1 \
  --batch-size 4096 \
  --hidden 32 \
  --cost-grid-bps 0,7,15,30 \
  --bootstrap-samples 50 \
  --bootstrap-block-size 20 \
  --output-dir artifacts/public_data_validation_cross_market_5
```

`--preset cross-market-5` resolves to the same five tickers as
`--tickers SPY,QQQ,TLT,GLD,AGG`.

## Environment

| Field | Value |
|---|---|
| OS | Windows 11 (Windows-11-10.0.26200-SP0) |
| Python | 3.14.1 |
| PyTorch | 2.15.0+cpu |
| CUDA | unavailable |
| Device | CPU |
| Runtime | about 23 s wall clock, including the yfinance download |
| yfinance warnings | none besides the download progress bar; no HTTP 429, no empty data |

## Results

Effective cost is 7 bps.

| strategy | ann_return | ann_vol | sharpe | max_dd | turnover | cost_drag_cumulative | gross_ann_return | gross_sharpe | info_ratio | alpha_ann | final_equity | ann_return_ci_low | ann_return_ci_high | sharpe_ci_low | sharpe_ci_high |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| equal_weight | 0.0463 | 0.1058 | 0.4808 | 0.2337 | 0.0005 | 0.0007 | 0.0465 | 0.4825 |  |  | 1.1979 | -0.0235 | 0.1749 | -0.1616 | 1.5259 |
| momentum_20 | 0.0270 | 0.1627 | 0.2448 | 0.3198 | 0.1499 | 0.2107 | 0.0830 | 0.5765 | -0.0843 | -0.0194 | 1.1119 | -0.0636 | 0.2078 | -0.3231 | 1.2085 |
| alpha101_mean | -0.2000 | 0.1573 | -1.3392 | 0.6254 | 0.5682 | 0.7987 | -0.0221 | -0.0670 | -2.0693 | -0.2363 | 0.4107 | -0.2916 | -0.0401 | -2.1597 | -0.1887 |

## Cost Sensitivity

The same generated weights are re-scored under alternative effective costs.

| cost_scenario | strategy | ann_return | sharpe | max_dd | turnover | cost_drag_cumulative | final_equity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00_bps | equal_weight | 0.0465 | 0.4825 | 0.2337 | 0.0005 | 0.0000 | 1.1987 |
| 0.00_bps | momentum_20 | 0.0830 | 0.5765 | 0.2701 | 0.1499 | 0.0000 | 1.3744 |
| 0.00_bps | alpha101_mean | -0.0221 | -0.0670 | 0.3188 | 0.5682 | 0.0000 | 0.9147 |
| 7.00_bps | equal_weight | 0.0463 | 0.4808 | 0.2337 | 0.0005 | 0.0007 | 1.1979 |
| 7.00_bps | momentum_20 | 0.0270 | 0.2448 | 0.3198 | 0.1499 | 0.2107 | 1.1119 |
| 7.00_bps | alpha101_mean | -0.2000 | -1.3392 | 0.6254 | 0.5682 | 0.7987 | 0.4107 |
| 15.00_bps | equal_weight | 0.0461 | 0.4789 | 0.2337 | 0.0005 | 0.0015 | 1.1969 |
| 15.00_bps | momentum_20 | -0.0336 | -0.1243 | 0.3726 | 0.1499 | 0.4515 | 0.8724 |
| 15.00_bps | alpha101_mean | -0.3642 | -2.7294 | 0.8411 | 0.5682 | 1.7115 | 0.1643 |
| 30.00_bps | equal_weight | 0.0457 | 0.4753 | 0.2337 | 0.0005 | 0.0030 | 1.1951 |
| 30.00_bps | momentum_20 | -0.1380 | -0.7794 | 0.5339 | 0.1499 | 0.9030 | 0.5530 |
| 30.00_bps | alpha101_mean | -0.5872 | -5.0991 | 0.9710 | 0.5682 | 3.4230 | 0.0293 |

## Audit

`scripts/audit_validation_report.py artifacts/public_data_validation_cross_market_5/summary.json`
reported `report passed all audit checks`.

## Interpretation And Caveats

- The harness runs end to end on a non-A-share public universe with no
  proprietary data, and yfinance returned a complete panel (tradable ratio
  1.0000). That is all this run establishes.
- With five instruments and `top_quantile=0.2`, each long-only selection
  strategy holds a single ETF at a time. `momentum_20` and `alpha101_mean` are
  therefore concentrated single-name rotations, and the cross-sectional factor
  rankings are very noisy at this width. The result says little about factor
  quality.
- `alpha101_mean` is roughly flat gross (`-0.0221`) and strongly negative net of
  costs (`-0.2000`) because of its turnover (`0.5682`). `momentum_20` is
  positive gross (`0.0830`) but turns negative at 15 bps and above. As with the
  A-share reports, the visible failure mode is turnover under transaction costs.
- The bootstrap intervals (50 samples) are wide and, for `equal_weight` and
  `momentum_20`, include zero. Do not read the point estimates as a ranking.
- The 2021-2024 window is short and one regime (including the 2022 rates shock,
  which hit `TLT` and `AGG`). Results are specific to it.
- Data-source limits: yfinance is an unofficial, rate-limited public endpoint
  with adjusted prices that can be revised; it is not point-in-time vendor data.
  The ETF universe is a fixed present-day selection, not a historical index
  membership. No borrow, tax, fund expense, or execution modelling is included.
- The validation pipeline's limit-move mask was designed for A-share price
  limits. It removed no cells in this run (tradable ratio 1.0000), but it is not
  a meaningful control for US ETFs.
- Generated artifacts are not committed (`artifacts/` is git-ignored). Re-run
  the command above to regenerate `summary.md`, `submission.md`, and the
  cost-sensitivity files.
- This is a validation diagnostic, not a trading recommendation or investment
  advice.

## Next Step

Per the issue, scale to `--preset etf-50 --max-tickers 20` only after this
smoke target has been reproduced on another machine or date, then to 50 once
provider stability is clear.
