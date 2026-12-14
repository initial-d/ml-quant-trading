# Changelog

## Unreleased

## 0.5.0 - Auditable factor research (2026-12-14)

### Upgrade and replay

- Upgrade with `python -m pip install -U mlquantx`. Use `mlquantx[data]`
  for optional public loaders. Regenerate features, predictions and weights
  together. The CLI checks linked inputs and respects missing forecasts.
- Re-run public validation produced through 0.4.1. Selection now uses only
  signal-date availability. Archived results have not been retroactively fixed.
- Compare the default target-difference accounting with [self-financing](docs/self_financing_backtest.md)
  or [constrained fills](docs/constrained_backtest.md). See [capacity](docs/capital_capacity.md),
  [cost-aware rebalancing](docs/cost_aware_rebalance.md) and [walk-forward training](docs/model_walk_forward.md).
- Inspect [daily IC inference](docs/factor_inference.md), streaming factors,
  optional linear rolling moments and the opt-in CUDA EWMA scan
  [with numerical caveats](docs/benchmarking.md).

### Chunked soft RankIC

- `RankICLoss` computes soft-rank columns in blocks above `chunk_size` (default
  256) and uses non-reentrant activation checkpointing in training. Pairwise
  temporary matrices grow as N × chunk_size rather than N², and backward
  recomputes blocks instead of retaining every sigmoid activation. The pairwise
  arithmetic remains quadratic and recomputation can cost more runtime.
- `chunk_size=None` retains the dense reference. The same soft-rank objective
  supports both-input and higher-order gradients; reduction rounding can differ
  across blocks/devices. Inputs must be aligned one-dimensional cross-sections.
  This is memory scaling support, not predictive-quality or speedup evidence.

### Purged date validation

- `TrainConfig.purge_dates` removes complete observed signal dates immediately
  before time validation. The default is zero; callers using multi-day labels
  can select a gap from their label horizon and information timing. Random splits
  reject a nonzero gap rather than claiming chronological isolation.
- `Trainer.split_info` and checkpoint `split.json` record effective batch/split
  modes, sample/date counts and date ranges for training, validation and purged
  partitions. The gap leaves validation dates unchanged and never sends purged
  samples to either loader. This is protocol support, not market-performance
  evidence or automatic detection of label overlap.

### Correlation-loss gradients

- The trainer automatically uses one complete observed date per batch for
  `ICLoss`/`RankICLoss`, shuffling dates rather than stocks across dates. Daily
  losses are averaged equally over dates. `batch_mode="date"` supports custom
  daily objectives; ordinary regression retains flat sample batching.
- Time validation now holds out complete latest dates, with no date shared
  between training and validation. `val_split` is a date fraction in this mode.
  Explicit random daily splits also preserve whole dates. Flat training no longer
  drops a dataset smaller than `batch_size`. These changes can alter historical
  model diagnostics; no archived performance result is revalidated here.

- `ICLoss` and `RankICLoss` return zero loss and zero gradients for constant
  prediction/label batches and singleton batches. Previously the reported loss
  could be zero while backward produced NaNs from `sqrt(0)`, poisoning optimizer
  state. Undefined batches contribute no learning signal; nonconstant batches
  retain the previous formula and gradients. Inputs must be aligned and finite.
- Empty/broadcast shapes are rejected. Sign-aware `gamma` and soft-rank
  `temperature` must be finite and positive. This is training correctness,
  not predictive-quality or investment evidence.

### Full-pipeline validation: execution coverage

- Reports now show joint factor-mask coverage, per-split training/prediction
  sample counts and skip reasons, finite predictions, and portfolio cash and
  P&L exposure dates. An untrained or all-cash MLP is explicitly marked as
  not evidence of model performance.
- Report audits surface coverage warnings. Full-panel metrics are preserved;
  differing warm-up/exposure dates are flagged instead of presenting them as
  matched-window comparisons. Synthetic reports identify their evidence class.

### Public validation: signal-date availability

- The generic and full AkShare validation scripts now select portfolios and
  predict scores using signal-date availability. Previously they also required
  next-day availability, so a known future halt or missing row changed today's
  holdings. Historical training labels and trailing IC estimates still require
  observations on both dates.
- New validation metadata records `availability_protocol`. Reports made with
  v0.4.1 or earlier need revalidation; changing the selection mask can change
  weights, turnover, and net performance. This is a causality fix, not alpha
  evidence or a halt-aware execution model.

### Markowitz optimiser: DPP form, reliability, and caching

- The risk term is now `sum_squares(F.T @ w)` with `Sigma = F F^T` instead of
  `quad_form(w, Sigma)` on a covariance parameter. The old form was not DPP, so
  cvxpy re-canonicalised the problem on every solve and the warm-start cache
  never took effect. It also certified the covariance PSD numerically, which
  failed intermittently (ARPACK no-convergence) when the look-back window was
  shorter than the universe; in a 60-day x 200-name stress test, 5 of 32
  solves raised, and the error bypassed the solver fallback.
- One problem is cached per universe size, so days with the same number of
  tradable names reuse it. On the demo's 199 out-of-sample rebalances the
  solve loop is about 1.6x faster; on rank-deficient random panels it is
  2.7-5x faster. Weights match the old form to within solver tolerance.
- `solve` raises a clear `ValueError` when `n * weight_cap` cannot reach the
  invested weight, and `mlquant portfolio` skips such days instead of logging
  a solver failure.

## 0.4.1 - Mask-First Factors and Halt-Safe Returns

### Mask-first limit masks and halt-safe returns

Factor values and backtest metrics change on panels with limit moves or halts;
re-run reports produced with 0.4.0.

The A-share validation reports and dashboard under `docs/` were produced before
this fix and now carry a protocol note; their numbers are unchanged.

- `mlquant features` now computes factors on a panel whose `mask` already
  excludes limit-move days, as the paper's mask-first protocol requires.
  Previously the limit mask was intersected with the factor output afterwards,
  which dropped the limit day but still let its price enter the next `window`
  days of every rolling factor.
- Added `mlquant.features.apply_limit_mask(panel, limit_pct=...)`, which
  returns the panel with limit days masked and prices unchanged.
- `scripts/public_data_validation.py` and
  `scripts/akshare_csi300_full_pipeline.py` now apply the board-aware limit
  mask before computing factors and before selecting the tradable universe.
  Non-A-share tickers are unaffected. `metadata.json` records the protocol
  under `limit_mask`.
- `Panel.returns` without `last_close` now measures each return from the last
  tradable close. Loaders zero-fill halted prices, so the previous-row formula
  booked a halt as -100 % and the resumption as a huge gain.
- `mlquant portfolio` and `mlquant backtest` use `Panel.returns` instead of
  raw `close[t] / close[t-1]`, so zero-filled halts no longer corrupt the
  covariance history or backtest P&L.
- The limit-move return proxy uses the same halt-aware returns, so a
  resumption day is no longer flagged as a limit move.

## 0.4.0 - Out-of-Sample Evaluation and Lighter Install

This release contains breaking changes; see **Upgrading** below.

### Upgrading from 0.3.x

- Public-data loaders need the new extra:
  `python -m pip install -U 'mlquantx[data]'`. Without it,
  `load_akshare_panel`, `load_baostock_panel`, and `load_yfinance_panel` raise
  an `ImportError` that names the extra.
- `mlquant demo` metrics now cover only the out-of-sample window and will
  differ from 0.3.x reports, which were in-sample. Set `train_frac` in the
  config to move the split.
- Code that calls `Trainer` directly now gets a chronological validation split;
  pass `val_split_mode="random"` to reproduce 0.3.x training.
- `run_backtest` charges the initial entry trade. Results only change when the
  first weight row is non-zero.

### Out-of-sample demo and board-aware limit masks

- `mlquant demo` / `mlquant train` now train only on the first `train_frac`
  (default `0.6`) of dates, and `mlquant backtest` scores only the remaining
  out-of-sample window. Previously the demo trained, predicted, and backtested
  on the same dates, so its metrics were in-sample. `summary.json` gains an
  `evaluation` block with both windows. Demo metrics change as a result.
- `Trainer` validation now holds out the most recent samples
  (`val_split_mode: time`) instead of a shuffled split that mixed adjacent
  days; `val_split_mode: random` keeps the old behaviour.
- Added `mlquant.features.board_limit_pct` and `limit_pct: board` so the
  limit-move proxy uses ±20 % for STAR / ChiNext and ±30 % for BSE names.
  `limit_move_mask` accepts scalar, `[N]`, or `[T, N]` thresholds.
- `gen-data` now saves the panel's optional `amount`, `limit_up`, `limit_down`,
  and `last_close` fields, so the demo's limit mask uses the synthetic
  exchange limit prices instead of the return proxy.
- Removed `src/mlquant/features.py`, which was shadowed by the
  `mlquant.features` package and could never be imported.
- `run_backtest` now charges transaction cost on the initial entry from a
  flat book (row 0). Runs whose first weight row was already non-zero report
  slightly higher `cost_drag_cumulative`; runs that start flat are unchanged.

### Packaging and repository layout

- AkShare, Baostock, and yfinance moved from required dependencies to the new
  `data` extra (`pip install 'mlquantx[data]'`); `dev` includes it. Loaders
  raise an `ImportError` naming the extra when a provider is missing, and the
  synthetic demo no longer installs them.
- Ruff now enforces the full pyflakes (`F`) rule family on `src` and `tests`;
  unused imports and variables were removed.
- Launch, outreach, and release-draft pages moved to `docs/maintainer/`, with
  an index at `docs/maintainer/README.md`. Research and validation docs stay
  in `docs/`.

### System-One decision evaluation

- Added `mlquant systemone build-state` to generate typed portfolio decision
  state JSON directly from local pipeline artifacts.
- Added `mlquant systemone evaluate` to score typed portfolio decisions with
  offline realized forward returns.
- Added decision diagnostics for action-label accuracy, target-weight forward
  return, turnover, estimated one-period cost, and hindsight regret.
- Documented the full `build-state -> decide -> evaluate` workflow while keeping
  realized returns out of the decision step.

## 0.3.1 - System-One Portfolio Decision Adapter

This release turns the research pipeline into a typed portfolio-decision surface
without changing the project's research-only boundary.

### System-One and Jev-style decision interface

- Added `mlquant.systemone`, a preview System-One-compatible portfolio decision
  adapter for structured research state.
- Added `mlquant systemone decide`, which converts portfolio state plus typed
  questions into typed answers such as `asset_action`, `target_weight`,
  `trade_allowed`, `risk_bucket`, and `max_participation_rate`.
- Framed the interface as Jev-style in shape: structured state and typed
  questions in, typed portfolio-intent answers out.
- Kept the integration explicit: it is not Jev-certified, does not publish
  calibrated probabilities, and does not create broker orders.

### Documentation and positioning

- Reworked the README around the main reference points: runnable baseline,
  mask-first factor research, cost-aware validation, and System-One portfolio
  decisions.
- Added `docs/systemone_adapter.md` with the state contract, question contract,
  output shape, and release boundary.
- Updated `docs/start_here.md` with the decision adapter path.

### Verification

- Added tests for asset actions, target weights, tradability blocking, default
  question expansion, custom questions, and CLI output.
- Synchronized package metadata, `mlquant.__version__`, and citation metadata
  at `0.3.1`.

## 0.2.6 - PyPI-to-GitHub Contributor Path

This patch turns the packaged demo into a discovery path for the source and
community without adding friction to the first run.

### Conversion and contributor flow

- Added the repository, reproduction-report form, and a lightweight Star prompt
  to the successful `mlquant demo` completion message.
- Embedded source and reproduction links in generated Markdown and JSON reports
  so shared results remain traceable to the project.
- Put the source-checkout path beside the PyPI quick start in the English,
  Simplified Chinese, Traditional Chinese, PyPI, and documentation landing pages.
- Added dedicated PyPI project links for source code and Discussions.

### Verification

- Added CLI coverage for the post-demo next steps.
- Added report-schema coverage for repository and reproduction links.
- Kept the CTA behind successful completion of all five demo stages.

## 0.2.5 - Portable Packaging and Reproducibility Artifacts

This release makes the zero-account demo portable beyond a source checkout and
publishes the project as an installable Python distribution. It also packages
the reproducibility artifacts added after v0.2.4.

### Packaging and first run

- Packaged the deterministic small demo config inside the `mlquant` wheel.
- Made `mlquant demo` resolve its bundled config when `--config` is omitted, so
  it can run from any working directory after installation.
- Preserved explicit `--config PATH` behavior for repository and custom runs.
- Added regression coverage for isolated-directory execution and configuration
  synchronization.
- Modernized package license metadata for current PyPI tooling.

### Hugging Face artifacts

- Added a deterministic exporter for a viewer-ready synthetic OHLCV dataset and
  synthetic MLP smoke-test checkpoint.
- Added dataset/model cards, checksums, factor-order metadata, and an explicit
  safety boundary that rejects non-synthetic configs.
- Documented the authenticated upload and post-upload verification workflow.

### Documentation and contributor evidence

- Linked the live Hugging Face dataset and model to the paper metadata.
- Refreshed the Chinese project landing page with downloadable artifacts,
  v0.2.4 metric-clarity context, and contributor credit.
- Kept the public-data and synthetic-artifact boundaries explicit: the packaged
  demo and Hugging Face artifacts are reproducibility aids, not alpha claims.

## 0.2.4 - Metric Clarity and Contributor-Led Review

This patch release turns an external review finding into a clearer reporting
contract. The backtest engine's cost total was mathematically correct, but its
old name made it easy to compare a cumulative value with annualized neighbors.
The release makes the time basis explicit without inventing a misleading
derived metric.

### Metric clarity

- Renamed the primary output from `cost_drag` to `cost_drag_cumulative`.
- Kept `cost_drag` as a compatibility alias in metrics and `BacktestResult` for
  existing scripts and archived reports.
- Updated summary tables, cost-sensitivity output, report aggregation, and
  report auditing to write the explicit name and read the legacy one.
- Added a metric glossary with unit and time basis for every validation column.
- Added regression tests for duration scaling, fee scaling, and the legacy alias.
- Added a technical case study crediting
  [@sergio12S](https://github.com/sergio12S) and
  [PR #47](https://github.com/initial-d/ml-quant-trading/pull/47).

### Dashboard and onboarding

- Added a cost-sensitivity line chart to the README and validation dashboard.
- The full AkShare CSI 300 pipeline now exports `equity_curves.csv` for future
  daily equity-curve visualizations.
- AkShare ticker downloads now retry transient request failures before marking a
  ticker as unavailable.
- The full AkShare CSI 300 pipeline now refuses to publish validation outputs
  when the panel tradable ratio falls below `--min-tradable-ratio`.
- Removed the manual Colab report-copy step so first-time contributors can use
  the generated artifact directly.
- Tightened the README first screen around the runnable path, cost-aware
  evidence, and community contributions.
- Synchronized the package metadata and `mlquant.__version__` at `0.2.4`.

## 0.2.3 - Daily 213-Factor Validation Dashboard

This patch release promotes the daily 213-factor AkShare CSI 300 validation into
a first-class dashboard entry. It keeps the project validation-first: the result
is a public-data approximation with transaction costs, not a deployable trading
claim or exact paper reproduction.

### Highlights

- Added a README Validation Dashboard so the latest maintained public-data
  snapshot is visible from the project homepage.
- Added `docs/validation_dashboard.md` as the stable dashboard entry point for
  daily 213-factor validation results and caveats.
- Added `scripts/akshare_csi300_full_pipeline.py` for the daily full-factor
  AkShare CSI 300 validation path.
- Documented the full 213-factor daily report at
  `docs/validation_akshare_csi300_full_pipeline_20260729.md`.
- Added contributor acknowledgement for
  [@redamancy231-create](https://github.com/redamancy231-create), whose AkShare
  loader PR made the zero-auth A-share validation path possible.
- Updated the package version to `0.2.3`.

### Validation Notes

- The main comparison stays daily. Weekly rebalancing can be useful as a
  sensitivity check, but it can also hide the turnover problem this validation
  is meant to measure.
- At 7 bps effective cost, `factor_mean_buffered_daily` outperformed
  `equal_weight_daily` on annual return, Sharpe, and final equity.
- The naive daily 213-factor portfolio retained gross evidence but lost much of
  the edge to turnover and cost drag, which is documented as part of the result.
- The run uses current CSI 300 membership resolved from public endpoints, not
  historical point-in-time membership.

## 0.2.2 - AkShare Public A-Share Validation

This patch release adds a zero-auth A-share public-data validation path through
AkShare and records the first CSI 300-scale public run. It does not change the
research claim or convert the project into a trading recommendation.

### Highlights

- Added AkShare as a CLI-accessible source for `scripts/public_data_validation.py`.
- Added dynamic `csi-300` / `hs300` presets that resolve current CSI 300
  constituents from AkShare/CSI public endpoints at runtime.
- Added AkShare ticker normalization for common A-share code formats such as
  `600519`, `sh.600000`, `000001.SZ`, and `SZ300750`.
- Added source-limitation metadata to generated validation reports.
- Documented the AkShare CSI 300 command in `docs/public_data_validation.md`.
- Added the tracked report
  `docs/validation_akshare_csi300_20260729.md`.
- Added a daily 213-factor AkShare CSI 300 public-data approximation in
  `docs/validation_akshare_csi300_full_pipeline_20260729.md`.

### Validation Notes

- The CSI 300 report used 300 current constituents, 969 returned trading dates,
  and a 96.25% tradable-cell ratio over 2021-01-04 to 2024-12-31.
- The generated report audit passed with one expected warning: two current
  constituents had no data over the requested window.
- The resolved CSI 300 universe is not historical point-in-time membership; it
  is a public-data reproducibility benchmark, not a full paper reproduction or
  deployable alpha claim.
- In the daily 213-factor public run, the buffered factor portfolio outperformed
  equal weight after 7 bps effective costs, while the naive daily factor
  portfolio showed how excessive turnover can consume gross factor edge.

## 0.2.1 - Validation Entrypoints and Outreach Follow-through

This patch release improves the public reproduction funnel after the `v0.2.0`
validation release. It does not change the research claim or add a new trading
signal; it makes the existing validation surface easier to find, run, and
follow up.

### Highlights

- Fixed the Colab Baostock demo bootstrap so fresh runtimes clone the canonical
  `initial-d/ml-quant-trading` repository.
- Added the Colab demo to the tracked public entry points.
- Added a follow-up validation digest for the outreach and reproduction surface.
- Tracked external validation-oriented discussions around backtest correctness,
  public-data blockers, Qlib reconciliation, and replay-safe research contracts.
- Refreshed the visibility pulse after the outreach window.

### Validation Notes

- The project remains research-only and validation-first.
- Public-data failures, rate limits, and blocked reproductions should be reported
  as blockers rather than converted into empty benchmark claims.
- `v0.2.1` is mainly an entrypoint and documentation patch over `v0.2.0`.

## 0.2.0 - Public Validation and Contributor Workflow

This release moves `ml-quant-trading` beyond the first public baseline and into
a more reviewable open-source research workflow.

### Highlights

- Added first-class public validation paths:
  - synthetic reproducibility baseline
  - Baostock A-share validation report
  - yfinance rate-limit troubleshooting and smoke-test workflow
- Added Baostock as a CLI-accessible public-data source.
- Hardened neutralization and Baostock data handling with additional tests.
- Added an English factor handbook for the 213-factor research surface.
- Added Chinese README summaries in `README.zh-CN.md` and `README.zh-TW.md`.
- Added a contributor pairing workflow for public-data validation and benchmark
  reports.
- Added security reporting guidance in `SECURITY.md`.
- Refreshed community outreach and visibility tracking docs.

### Validation Notes

- The public reports are validation diagnostics, not evidence of deployable
  alpha.
- Public-data reports currently show that simple baselines remain difficult to
  beat after costs.
- yfinance may return HTTP 429 rate limits; contributors should run a small
  smoke test before scaling to larger ETF universes.

## 0.1.0 - Public Research Baseline

This is the first public baseline release of `ml-quant-trading`.

### Highlights

- End-to-end synthetic factor-to-backtest pipeline.
- 213 factor dimensions:
  - 204 hand-crafted legacy factors.
  - 9 curated Alpha101-style factors.
- Mask-aware PyTorch tensor primitives for cross-sectional panels.
- Limit-up, limit-down, and halt bias correction.
- MLP and Transformer model baselines.
- Sign-aware losses: AdjMSE, IC, and RankIC.
- Cross-sectional Markowitz portfolio optimization.
- Vectorized backtesting and metrics.
- Public-data factor IC notebook.
- Tensor factor benchmark script.
- CI across Python 3.9, 3.10, and 3.11.
- Citation metadata through `CITATION.cff`.

### Good First Contributions

- Run `make benchmark` and submit a benchmark issue.
- Try the public-data notebook and report reproducibility issues.
- Add one public-data case study.
- Improve factor family documentation.
- Add tests for neutralization and backtest edge cases.

### Notes

The repository is for research and engineering experimentation. It does not provide
financial advice or live trading recommendations. Proprietary market data used in the
paper cannot be redistributed, so the public reproduction paths focus on synthetic data
and public-data examples.
