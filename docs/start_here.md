# Start Here

This page is the fastest path from discovering the repository to running something useful.

## 1. Pick Your Path

| If you are... | Start with |
|---|---|
| Exploring in a browser | [Interactive cost, mask and fill examples](https://initial-d.github.io/ml-quant-trading/explorer.html) |
| New to the project | `pip install mlquantx && mlquant demo` |
| A quant researcher | `notebooks/public_factor_ic.ipynb` |
| An ML engineer | `make benchmark` |
| Using DeepSeek Harness or a coding agent | [DeepSeek Harness Recipe](deepseek_harness_recipe.md), [`AGENTS.md`](../AGENTS.md), and [Agent Reproducibility Guide](agent_reproducibility.md) |
| Evaluating a quant agent | [Quant Agent Reproducibility Target](quant_agent_reproducibility_target.md) |
| Exposing pipeline state as typed portfolio decisions | [System-One-Compatible Adapter](systemone_adapter.md) |
| Ready to customize | Clone the repository and install `-e '.[dev]'` |
| A contributor | Submit a reproduction report or choose a `good first issue` |
| A paper reader | `docs/reproducing_paper.md` |
| Submitting evidence | [Reproducibility Contract](reproducibility_contract.md) |

## 2. Run the Small Pipeline

```bash
python -m pip install mlquantx
mlquant demo
```

Expected local runtime:

- CPU-only laptop: about 30-90 seconds after dependencies are installed.
- Memory: the small config is designed for ordinary laptops and CI runners.
- GPU: not required for the quick start.

This runs the synthetic-data pipeline end to end:

1. generate a masked OHLCV panel
2. compute factor features
3. train a model
4. build a portfolio
5. run a backtest

Expected artifact directories:

```text
artifacts/small/
data/processed/
```

If the command succeeds, you should see each pipeline stage finish without a traceback.
The exact metric values can vary across Python, PyTorch, BLAS, and solver versions, so
the quick-start check is "the full pipeline completes" rather than "the final number is
identical on every machine."

Typical successful output includes lines like:

```text
wrote artifacts/small/panel.pt  (500 dates x 200 stocks)
wrote features: torch.Size([500, 200, 213])
wrote predictions: torch.Size([500, 200])
wrote weights: (500, 200)

Backtest summary
```

During the portfolio step, `cvxpy` or `scipy` may print numerical warnings on some
machines. Treat them as warnings unless the command exits with an error or the final
`Backtest summary` is missing.

When the packaged demo works and you are ready to change the research pipeline:

```bash
git clone https://github.com/initial-d/ml-quant-trading.git
cd ml-quant-trading
python -m pip install -e '.[dev]'
```

The generated `summary.md` and `summary.json` include the repository and
[reproduction report](https://github.com/initial-d/ml-quant-trading/issues/new?template=reproduction_report.yml)
links so successful and failed runs can become useful community evidence.

If you have a portfolio decision state JSON, run:

```bash
mlquant systemone decide \
  --state artifacts/systemone/decision_state.json \
  --output artifacts/systemone/portfolio_decision.json
```

This is a local preview adapter for research portfolio intent, not broker
execution or a change to the paper's claims. See the
[state and question contract](systemone_adapter.md).

If the run helped your work, a Star helps other researchers find the baseline.
If you changed or evaluated the pipeline, a fork, issue, or reproduction report
is more informative.

### Build a Panel from a Two-Asset CSV

From the repository root, run the [synthetic CSV example](../scripts/panel_from_csv_example.py).
It sorts four dates, orders the columns as `AAA`, `BBB`, and builds a `(4, 2)`
mask. The CSV skips `BBB` on `2024-01-02`, so the second row of the mask is
`[True, False]`. The missing close stays at zero without forward-filling.

```bash
python scripts/panel_from_csv_example.py
python -m pytest tests/test_panel_from_csv_example.py
```

## 3. Try a Public-Data Notebook

Since v0.4.0, public-data loaders require the optional `data` extra:

```bash
python -m pip install --upgrade 'mlquantx[data]'
```

A source checkout installed with `.[dev]` already includes it. A-share or
halt-bearing reports produced before v0.4.1 need to be re-run with the mask-first
and halt-safe protocol; see the [release notes](https://github.com/initial-d/ml-quant-trading/releases/tag/v0.4.1).

Before interpreting any result, skim the
[Research Card](research_card.md). It explains the intended use, non-goals,
data assumptions, and current validation status in one place.

Open:

```text
notebooks/public_factor_ic.ipynb
```

The notebook uses public data when available and falls back to a synthetic panel so the
workflow remains runnable.

For a fixed public-data reference run, see:

```text
docs/public_data_mini_reproduction.md
```

That note records the ticker universe, date range, factor subset, and expected one-day
rank IC summary from the maintainer run.

## 4. Use A Reproducible Container

If you use VS Code or GitHub Codespaces, open the repository in the included Dev
Container:

```text
.devcontainer/devcontainer.json
```

The container installs Python 3.11 and runs:

```bash
python -m pip install -e '.[dev]'
```

This is the most reproducible path for first-time contributors who do not want to debug
local Python environments.

## 5. Submit a Useful First Contribution

The fastest useful contributions are:

- run `make benchmark` and submit the result
- report whether the public-data notebook worked for you
- add one caveat or assumption to the docs
- improve a factor-family explanation
- add one small test for an edge case

Good current entry points:

- [Collect community CPU/GPU benchmark results](https://github.com/initial-d/ml-quant-trading/issues/7)
- [Submit a structured Colab or local reproduction report](https://github.com/initial-d/ml-quant-trading/issues/new?template=reproduction_report.yml)
- [提交中文 Colab 或本地复现报告](https://github.com/initial-d/ml-quant-trading/issues/new?template=reproduction_report_zh.yml)
- [Follow the reproducibility contract](reproducibility_contract.md) when reporting benchmark or validation evidence
- [Join the Agent Quant Benchmark Challenge](https://github.com/initial-d/ml-quant-trading/discussions/66) for agent, DSH, or redacted private-evaluation reports
- [Pair on a public-data validation or benchmark contribution](https://github.com/initial-d/ml-quant-trading/issues/22)

## 6. What Not to Expect

This project is not:

- a live trading bot
- financial advice
- a source of proprietary market data
- a guarantee that historical backtests will generalize

It is a research and engineering baseline for factor computation, model training,
portfolio construction, and backtesting.
