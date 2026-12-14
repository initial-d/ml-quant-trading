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
| CPU | Intel Core i7-14700HX |
| Runtime | about 23 s wall clock, including the yfinance download |
| yfinance warnings | none besides the download progress bar; no HTTP 429, no empty data |

## Provenance

| Field | Value | Source |
|---|---|---|
| Repository commit | `f0095b9c9df15abc7fb56d36adc0283b741ad692` (`main` at the time; the branch had no other commits when the run happened) | `git reflog` of the clone: checkout at 15:02:24 +03:00, first new commit at 15:17:02 +03:00, run at 15:10 +03:00 |
| Working tree | Not recorded at run time. The tree was freshly cloned 8 minutes earlier and is clean now; the only change committed afterwards adds this report and two index links, so no tracked code differed from the commit above. Uncommitted edits to the docs before the run cannot be ruled out | Reconstructed, not captured |
| CPU | Intel Core i7-14700HX (run on CPU, no CUDA) | `Get-CimInstance Win32_Processor` on the same machine |
| yfinance retrieval time | Not logged separately. The download finished in the last part of the roughly 23 s run, so it happened between about 15:10:12 and 15:10:35 +03:00 (12:10:12 to 12:10:35 UTC) on 2026-12-06 | `generated_at_utc` in `metadata.json` (`2026-12-06T12:10:35+00:00`) is written after the download; matches the yfinance cache file mtime (15:10:35 +03:00) |
| Seed | 7 (effective). The command does not pass `--seed`, so it uses the CLI default (`default=7` in `scripts/public_data_validation.py`); the bootstrap seed base is also 7 | `metadata.json` fields `seed` and `bootstrap_seed_base` |

Run artifacts, copied unchanged from `artifacts/public_data_validation_cross_market_5/`:

- [`metadata.json`](audits/cross-market-5-yfinance-20261206/metadata.json)
- [`summary.json`](audits/cross-market-5-yfinance-20261206/summary.json) (results and cost-sensitivity rows; the tables above match it)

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
reported `report passed all audit checks`. It was re-run on the archived
[`summary.json`](audits/cross-market-5-yfinance-20261206/summary.json) and gave
the same result.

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
- `metadata.json` and `summary.json` are committed under
  `docs/audits/cross-market-5-yfinance-20261206/`; the rest of `artifacts/` is
  git-ignored. Re-run the command above to regenerate `summary.md`,
  `submission.md`, and the cost-sensitivity files.
- This is a validation diagnostic, not a trading recommendation or investment
  advice.

## Follow-up for issue #22: 20 ETFs (2026-12-13)

[Check the arithmetic in Colab](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/etf_costs.ipynb) · [Explore the cost grid](https://initial-d.github.io/ml-quant-trading/explorer.html) · [Saved Linux run 1 CSV](audits/etf20-20261213/cost_sensitivity.csv)

This public-data follow-up checks whether the same three baselines can be
evaluated on a wider panel after the earlier provider failures in
[issue #22](https://github.com/initial-d/ml-quant-trading/issues/22). The first
20 symbols of `etf-50` were fixed before running:
`SPY, QQQ, IWM, DIA, VTI, VOO, VEA, VWO, EFA, EEM, AGG, BND, TLT, IEF, SHY, LQD, HYG, GLD, SLV, USO`.
At the default 20% selection fraction, the rotation baselines can hold up to
four ETFs when all scores are eligible.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for run in 1 2; do
  python scripts/public_data_validation.py \
    --source yfinance --preset etf-50 --max-tickers 20 \
    --start 2021-01-01 --end 2025-01-01 --device cpu \
    --models equal_weight,momentum_20,alpha101_mean --seed 7 \
    --costs-bps 5 --slippage-bps 2 --cost-grid-bps 0,7,15,30 \
    --bootstrap-samples 50 --bootstrap-block-size 20 \
    --output-dir "artifacts/run-$run"
  python scripts/audit_validation_report.py "artifacts/run-$run/summary.json"
done
```

All six live downloads returned 1,005 dates (2021-01-04 through 2024-12-31)
and all 20 tickers, with 20,100 tradable input cells and no partial tickers.
Each report passed the audit. These are fixed-universe, daily public-data
diagnostics with 5 bps transaction cost plus 2 bps slippage in the main run.
They have no learned model, no historical membership reconstruction and no
execution, tax, or market impact model.

| Evidence | Clean checkout | Environment |
| --- | --- | --- |
| [Initial two Linux runs and raw reports](https://github.com/initial-d/ml-quant-trading/actions/runs/49113198979) | `6ecedcae62bdbc0abb414640e8e11ab2331568bd` | Ubuntu 24.04, Linux 7.0.0-1020-azure, AMD EPYC 9V45, CPU, PyTorch 2.15.0+cpu |
| [Linux refetch and fixed-input replay, including field hashes](https://github.com/initial-d/ml-quant-trading/actions/runs/49113359512) | `df7c82941cf06f9e1d0a0025bdbbc714af05390a` | Ubuntu 24.04, Linux 7.0.0-1020-azure, AMD EPYC 9V45, CPU, PyTorch 2.15.0+cpu |
| Two local corroboration runs | `a2aa22774f42efed574df1413beb6a40206ff4e0` | macOS 26.6.2, Apple M5, CPU, PyTorch 2.15.0 |

All runs used Python 3.11.18, yfinance 1.8.0, NumPy 2.4.6, and pandas 3.1.2
with CUDA unavailable. The Linux evidence branches add only the run workflow
and, for the replay, the temporary panel capture and hashing wrapper. The
validation implementation is identical to the local commit. Live retrievals
were between 13:06:32 and 13:08:47 UTC on 2026-12-13. GitHub Actions artifacts
contain the generated reports, logs, commands, and package versions.

Annualized return from the first Linux run, re-scoring the same weights at
each effective cost:

| Strategy | 0 bps | 7 bps | 15 bps | 30 bps |
| --- | ---: | ---: | ---: | ---: |
| Equal weight | 4.82% | 4.80% | 4.78% | 4.74% |
| 20-day momentum | 3.12% | −3.58% | −10.71% | −22.71% |
| Alpha101 mean | 6.81% | −11.04% | −27.82% | −51.26% |

Mean daily turnover was 0.05%, 19.05% and 51.84% respectively. The engine
charges the full absolute target change including entry. Reported turnover
halves adjacent changes and excludes entry. For momentum, 2 × 19.05% × 0.0007
× 252 approximates 6.72 percentage points of annual charges before compounding.
Constant targets omit trades to correct drift. These simple baselines do not
evaluate the A-share models in the paper.

Both rotation baselines changed from positive at 0 bps to negative at 7 bps
in every live run. At 7 bps, momentum ranged from −3.58% to −3.57% on Linux
and rounded to −2.39% in both macOS runs. The cause of that cross-environment
difference was not isolated. The Linux refetch changed the hashes for open,
high, low, close, and proxy VWAP despite identical coverage. Replaying the
first captured panel in a new process reproduced every strategy metric and
cost sensitivity row exactly. Identical inputs reproduced the calculation
on that runner. Live Yahoo downloads can return different values.
