# How 7 basis points changed the sign of two ETF backtests

[简体中文](article_etf_costs.zh-CN.md) · [Explore all four cost levels](https://initial-d.github.io/ml-quant-trading/explorer.html) · [Open the notebook](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/etf_costs.ipynb)

What if we keep every portfolio target and change only the cost of moving between them?
In a fixed basket of 20 ETFs, the 20-day momentum baseline went from **+3.12% to
−3.58% annualized**. Equal weight barely moved. The difference starts with what
the backtest charges for.

This is a public-data engineering exercise using three simple rules. It trains
no model and does not test the [paper’s](https://arxiv.org/abs/2507.07107)
A-share portfolio or its bias correction.

![Annualized returns at zero and seven basis points](assets/etf-costs.svg)

## Follow the turnover

The first Linux run used 1,005 daily observations from January 2021 through
December 2024. At each date we re-scored the same targets with a flat charge
per unit of absolute change. Seven basis points means 0.0007, split into five
for transaction costs and two for slippage.

| Baseline | Mean daily turnover | 0 bps | 7 bps | 15 bps | 30 bps |
|---|---:|---:|---:|---:|---:|
| Equal weight | 0.05% | 4.82% | 4.80% | 4.78% | 4.74% |
| 20-day momentum | 19.05% | 3.12% | −3.58% | −10.71% | −22.71% |
| Alpha101 mean | 51.84% | 6.81% | −11.04% | −27.82% | −51.26% |

The table reports annualized returns. Turnover is half the sum of absolute
target changes, averaged over adjacent dates. The engine charges the **full**
sum, including initial entry from cash. Moving 20% from A to B therefore costs
0.40 × 0.0007 = 0.00028, or 2.8 bps of portfolio value for that rebalance.

For momentum, 2 × 19.05% × 0.0007 × 252 gives about 6.72 percentage
points of simple annual charges, close to the observed 6.70-point difference.
Compounding and entry timing prevent exact equality. The CSV field
`cost_drag_cumulative` sums charges over the whole run.

Equal weight is a useful warning. The engine compares target vectors.
Prices can move actual holdings away from target even when the target stays
constant. This calculation omits the cost of correcting that drift.
[Cash accounting](self_financing_backtest.md) is a separate experiment.

## Repeating a download is another experiment

Both rotation rules changed sign in all six downloads. Momentum at 7 bps
rounded to −2.39% on macOS, versus −3.58% to −3.57% on Linux. Two Linux
downloads had the same coverage but different price hashes. Replaying one
captured input on the same runner reproduced every metric. We have not isolated
the cause of the cross-machine gap.

The basket was fixed in advance, with no historical membership reconstruction,
taxes, impact or order simulation. The rates are scenarios. The sign change
does not establish a universal break-even cost or a conclusion about future returns.

## Check the evidence

Start with [the 12 aggregate rows](audits/etf20-20261213/cost_sensitivity.csv)
from [Linux run 1](https://github.com/initial-d/ml-quant-trading/actions/runs/49113198979).
The [December 13 report](validation_yfinance_cross_market_5_20261206.md#follow-up-for-issue-22-20-etfs-2026-12-13)
includes the exact commands, commits, environments, tickers and replay logs.
Use the notebook to audit the saved numbers without fetching prices.
