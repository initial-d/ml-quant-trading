"""Local checks for the built-in research pipeline, not arbitrary third-party code."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from .backtest import (
    panel_trade_permissions,
    run_backtest,
    run_constrained_backtest,
    run_self_financing_backtest,
)
from .features import limit_move_mask
from .features.target import forward_return
from .research import factors, evaluate


def differences(a, b):
    valid = a.mask & b.mask
    changed = valid & ~torch.isclose(a.values, b.values, atol=1e-5, rtol=1e-5)
    return dict(
        mask_changes=int((a.mask != b.mask).sum()),
        value_changes=int(changed.sum()),
        compared=int(valid.sum()),
    )


def audit_features(batch, options):
    panel = batch.panel
    late = factors(panel, **options, mask_first=False)
    checks = {"mask_order": differences(batch, late)}
    del late
    # Remove the future and recompute, keeping exactly the original ticker axis.
    checks["prefix_checks"] = []
    checks["skipped_prefixes"] = []
    for stop in sorted({panel.n_dates * 2 // 3, panel.n_dates - 1}):
        if stop < 21:
            checks["skipped_prefixes"].append(stop)
            continue
        try:
            prefix = factors(panel.slice_dates(0, stop), **options)
        except RuntimeError as error:
            if "maximum size" not in str(error):
                raise
            checks["skipped_prefixes"].append(stop)
            continue
        observed = replace(batch, values=batch.values[:stop], mask=batch.mask[:stop])
        checks["prefix_checks"].append(dict(stop=stop, **differences(observed, prefix)))
    _, labels = forward_return(panel)
    mask = panel.mask
    checks.update(
        missing_cells=int((~mask).sum()),
        zero_volume_observations=int((mask & (panel.volume <= 0)).sum()),
        excluded_after_first_row=int(
            (mask & ~limit_move_mask(panel, limit_pct=options["limit_pct"]))[1:].sum()
        ),
        signals_without_next_observation=int((batch.mask.any(2)[:-1] & ~labels[:-1]).sum()),
        nonzero_missing_returns=int((~mask & (panel.returns != 0)).sum()),
    )
    return checks


def scenarios(panel, weights, costs):
    returns = panel.returns.numpy()
    buy, sell, policy = panel_trade_permissions(panel)
    rows = []
    for rate in sorted({0.0, costs, 15.0, 30.0}):
        simple = run_backtest(weights, returns, costs_bps=rate)
        ledger = run_self_financing_backtest(weights, returns, costs_bps=rate)
        gated = run_constrained_backtest(
            weights, returns, buy_allowed=buy, sell_allowed=sell, costs_bps=rate
        )
        rows.append(
            dict(
                bps=rate,
                target=simple.cumulative_equity.tolist(),
                drift=ledger.cumulative_equity.tolist(),
                constrained=gated.cumulative_equity.tolist(),
                unfilled=float(np.abs(gated.unfilled_trade_values).sum()),
                fees=float(gated.fees.sum()),
                traded=float(np.abs(gated.trade_values).sum()),
            )
        )
    return rows, policy


def screen(batch, stop, k):
    """Freeze a top-k screen on a prefix strictly before model training."""
    if not 1 <= k <= len(batch.names) or stop < 42:
        raise ValueError(
            "screening needs >=42 separate prefix dates and 1 <= top-k <= number of factors"
        )
    early = replace(
        batch,
        panel=batch.panel.slice_dates(0, stop),
        values=batch.values[:stop],
        mask=batch.mask[:stop],
    )
    scores = [row for row in evaluate(early) if row["metric"] == "RankIC" and row["dates"] >= 20]
    if len(scores) < k:
        raise ValueError("not enough factors with 20 valid screening dates")
    chosen = sorted(scores, key=lambda r: -abs(r["mean"]))[:k]
    names = tuple(r["factor"] for r in chosen)
    positions = [batch.names.index(n) for n in names]
    return replace(
        batch, names=names, values=batch.values[:, :, positions], mask=batch.mask[:, :, positions]
    ), chosen


def run_study(
    panel,
    options,
    costs,
    *,
    train=False,
    epochs=3,
    train_dates=None,
    test_dates=30,
    root=None,
    top_k=None,
):
    batch = factors(panel, **options)
    checks = audit_features(batch, options)
    stats = evaluate(batch)
    checks["tests"] = len(stats)
    checks["raw_significant"] = sum(r["p"] is not None and r["p"] < 0.05 for r in stats)
    checks["by_significant"] = sum(r["q_by"] is not None and r["q_by"] < 0.05 for r in stats)
    result = dict(
        device_policy="CPU training, IC and optimization. MPS delegates FP64 EWMA to CPU.",
        factor_policy="Supplied price bands" if panel.has_real_limits else "Absolute return proxy",
        dates=panel.n_dates,
        assets=panel.n_stocks,
        options=options,
        statistics=stats,
        checks=checks,
        costs_bps=costs,
        limitations=[
            "Ranked factors can differ between devices. Recheck on CPU before interpreting differences.",
            "Prefix checks sample the selected features only. Input revisions, survivor bias and external preprocessing are not tested.",
            "IC statistics use the full panel for retrospective diagnostics only. No features are selected from future labels.",
            "Absent bands use a return proxy for factors only. Missing returns are zero on masked rows. A supplied last_close sets the reference on resumption. Zero volume blocks fills. Close fills ignore queues, market impact, settlement and tax.",
            "Costs are one-way basis points per absolute change in target or traded notional, including entry. The MLP requests a final exit. Equal-weight diagnostics keep their target through the last date.",
            "These engineering checks do not establish profitability or reproduce licensed paper results.",
        ],
    )
    if train:
        if not any(row["compared"] for row in checks["prefix_checks"]):
            raise ValueError("no comparable prefix, supply more dates")
        if any(row["mask_changes"] or row["value_changes"] for row in checks["prefix_checks"]):
            raise ValueError(
                "selected factors changed when future dates were removed, run audit before training"
            )
        offset = 0
        if top_k is not None:
            offset = panel.n_dates // 3
            batch, selected = screen(batch, offset, top_k)
            result["screening"] = dict(
                end_exclusive=offset,
                selected=selected,
                rule="absolute mean RankIC, initial third only",
            )
            batch = replace(
                batch,
                panel=panel.slice_dates(offset, panel.n_dates),
                values=batch.values[offset:],
                mask=batch.mask[offset:],
            )
        weights, first, report = fit_weights(batch, epochs, train_dates, test_dates, root)
        report.update(row_offset=offset, features=batch.names)
        checks["fold_boundaries"] = [
            dict(
                train_label_end=f["last_training_label_row"] + offset,
                validation_start=f["split"]["partitions"]["validation"]["date_range"][0] + offset,
                validation_label_end=f["last_validation_label_row"] + offset,
                test_start=f["test_start"] + offset,
            )
            for f in report["folds"]
        ]
        first += offset
        result.update(training=report, portfolio="Walk-forward MLP / long-only Markowitz")
    else:
        first = 0
        weights = np.full(panel.mask.shape, 1 / panel.n_stocks)
        result.update(portfolio="Constant equal-weight diagnostic", training=None)
    sample = panel.slice_dates(first, panel.n_dates)
    rows, policy = scenarios(sample, weights, costs)
    row = next(r for r in rows if r["bps"] == costs)
    checks["drift_minus_target_wealth"] = row["drift"][-1] - row["target"][-1]
    checks["constrained_fees"] = row["fees"]
    checks["unfilled_notional"] = row["unfilled"]
    return dict(
        **result, scenarios=rows, execution=policy, timeline=[str(d)[:10] for d in sample.dates]
    )


def fit_weights(batch, epochs, train_dates, test_dates, root):
    from .models.losses import AdjMSELoss
    from .models.nets import MLPRegressor
    from .portfolio.markowitz import MarkowitzConfig, MarkowitzOptimizer
    from .training.trainer import TrainConfig
    from .training.walk_forward import WalkForwardConfig, train_walk_forward

    panel = batch.panel
    history = train_dates or int(0.6 * panel.n_dates)
    if history < 25 or history + 2 >= panel.n_dates or panel.n_stocks < 3:
        raise ValueError("need >=3 assets, >=25 training dates and >=3 later dates")
    config = WalkForwardConfig(train_dates=history, test_dates=test_dates, seed=42)
    fitted = train_walk_forward(
        batch.values,
        batch.mask.all(2),
        *forward_return(panel),
        model_factory=lambda: MLPRegressor(len(batch.names), hidden=32),
        loss_factory=lambda: AdjMSELoss(gamma=0.1),
        train_cfg=TrainConfig(epochs=epochs, save_dir=str(root)),
        cfg=config,
    )
    report = fitted.report
    first = report["oos_start"]
    returns = panel.returns.numpy()
    # Request an exit on the last row. Do not use tomorrow's observation mask.
    weights = np.zeros_like(returns, dtype=np.float64)
    cap = max(0.05, 1 / (panel.n_stocks - 1))
    optimizer = MarkowitzOptimizer(MarkowitzConfig(weight_cap=cap, risk_aversion=5))
    skipped = 0
    for t in range(first, panel.n_dates - 1):
        idx = np.flatnonzero(fitted.prediction_mask[t].numpy())
        if len(idx) * cap < 1 - 1e-10:
            skipped += 1
            continue
        weights[t, idx] = optimizer.solve(
            fitted.predictions[t].numpy()[idx], returns[max(0, t - 59) : t + 1, idx]
        )
    if not weights.any():
        raise ValueError("no feasible portfolio dates with these inputs")
    report.update(
        weight_cap=cap,
        skipped_cash_targets=skipped,
        risk_aversion=5,
        covariance="Ledoit-Wolf, up to 60 rows ending on signal date",
        terminal="zero target on final date, subject to execution permissions",
    )
    for fold in report["folds"]:
        if fold["last_validation_label_row"] >= fold["test_start"]:
            raise ValueError("validation label overlaps test")
    return weights[first:], first, report
