"""Audit externally computed rolling factors using local CSVs only."""
from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
import pandas as pd


def _read(path, required):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.empty or not set(required).issubset(frame.columns):
        raise ValueError(f"{path}: expected nonempty CSV with {', '.join(required)}")
    dates = pd.to_datetime(frame['date'], format='%Y-%m-%d', errors='raise')
    if not dates.dt.strftime('%Y-%m-%d').eq(frame['date']).all():
        raise ValueError(f"{path}: dates must be YYYY-MM-DD")
    frame['ticker'] = frame['ticker'].str.strip()
    if frame['ticker'].eq('').any() or frame.duplicated(['date', 'ticker']).any():
        raise ValueError(f"{path}: blank tickers or duplicate date/ticker keys")
    return frame.set_index(['date', 'ticker']).sort_index()


def _number(series):
    values = pd.to_numeric(series.replace('', np.nan), errors='raise').astype(float)
    if np.isinf(values).any():
        raise ValueError(f"{series.name}: infinite values are not allowed")
    return values


def _keys(mask):
    return [{'date': date, 'ticker': ticker} for date, ticker in mask.index[mask][:10]]


def _tally(mask):
    return {'count': int(mask.sum()), 'first_10': _keys(mask)}


def audit(quote_path, factor_path, window, compare_path=None):
    quotes = _read(quote_path, ('date', 'ticker', 'close', 'blocked'))
    scores = _read(factor_path, ('date', 'ticker', 'value'))
    close = _number(quotes['close'])
    if (close.dropna() <= 0).any() or not quotes['blocked'].isin(['0', '1']).all():
        raise ValueError('close must be positive or blank; blocked must be 0 or 1')
    if not scores.index.isin(quotes.index).all():
        raise ValueError('factor CSV contains keys absent from prices; include explicit missing-price rows')

    # The input calendar is the union of supplied dates. Reindexing makes an
    # omitted quote within that calendar a missing observation, not a shorter window.
    dates = quotes.index.get_level_values('date').unique()
    tickers = quotes.index.get_level_values('ticker').unique().sort_values()
    grid = pd.MultiIndex.from_product([dates, tickers], names=['date', 'ticker'])
    missing = close.reindex(grid).isna()
    blocked = quotes['blocked'].eq('1').reindex(grid, fill_value=False)
    blocked_window = blocked.unstack().rolling(window, min_periods=1).max().to_numpy().ravel() > 0
    missing_window = missing.unstack().rolling(window, min_periods=1).max().to_numpy().ravel() > 0
    value = _number(scores['value']).reindex(grid)
    has_value = value.notna()
    eligible = ~(missing | blocked)
    rank = value.groupby(level='date').rank(method='average', pct=True)
    screened = value.where(eligible).groupby(level='date').rank(method='average', pct=True)
    rank_changes = screened.notna() & ((rank - screened).abs() > 1e-12)
    eligible_count = (has_value & eligible).groupby(level='date').sum()

    report = {
        'schema_version': 1,
        'window': window,
        'dates': len(dates),
        'tickers': len(tickers),
        'quote_rows': len(quotes),
        'missing_quote_positions': int(missing.sum()),
        'blocked_positions': int(blocked.sum()),
        'supplied_scores': int(has_value.sum()),
        'scores_without_value_on_eligible_rows': _tally(eligible & ~has_value),
        'scores_on_ineligible_rows': _tally(has_value & ~eligible),
        'scores_with_blocked_input_in_declared_window': _tally(has_value & blocked_window),
        'scores_with_missing_input_in_declared_window': _tally(has_value & missing_window),
        'insufficient_history_scores': _tally(has_value & (np.repeat(np.arange(len(dates)), len(tickers)) < window - 1)),
        'percentile_rank_changes_after_excluding_ineligible_rows': _tally(rank_changes),
        'dates_with_missing_eligible_scores': int((eligible_count < eligible.groupby(level='date').sum()).sum()),
        'limitations': [
            'Window hits are risk flags, not proof the external factor consumed those inputs.',
            'Uses a trailing window including the signal date on the supplied calendar; earlier history is unknown.',
            'A blank score is not imputed. Rank sensitivity removes supplied scores for missing-price or blocked rows.',
            'No runtime, causality, P&L, or execution claims; blocked is caller-defined.',
        ],
    }
    if compare_path is not None:
        comparison = _read(compare_path, ('date', 'ticker', 'value'))
        if not comparison.index.isin(quotes.index).all():
            raise ValueError('comparison CSV contains keys absent from prices')
        other = _number(comparison['value']).reindex(grid)
        common = eligible & has_value & other.notna()
        left = value.where(common).groupby(level='date').rank(method='average')
        right = other.where(common).groupby(level='date').rank(method='average')
        report['comparison'] = {
            'common_eligible_scores': int(common.sum()),
            'primary_only_eligible_scores': _tally(eligible & has_value & other.isna()),
            'compare_only_eligible_scores': _tally(eligible & ~has_value & other.notna()),
            'rank_changes_on_common_universe': _tally(common & left.ne(right)),
        }
    return report


@click.command('factor-audit')
@click.option('--prices', required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help='Long CSV: date (YYYY-MM-DD), ticker, close (positive or blank), blocked (0/1).')
@click.option('--factors', required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help='Long CSV: date,ticker,value. One factor per file; blank or absent = missing.')
@click.option('--window', required=True, type=click.IntRange(min=1),
              help='Trailing input window in supplied calendar rows, including the signal row.')
@click.option('--compare-factors', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help='Optional second factor export (e.g. GPU); check ranks on the common eligible universe.')
@click.option('--json-out', type=click.Path(dir_okay=False, path_type=Path),
              help='Write detailed JSON to a new file. Use - for stdout.')
def factor_audit_command(prices, factors, window, compare_factors, json_out):
    """Check external rolling factors for blocked inputs and rank sensitivity, offline."""
    try:
        report = audit(prices, factors, window, compare_factors)
        payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
        if json_out == Path('-'):
            click.echo(payload, nl=False)
            return
        if json_out is not None:
            with json_out.open('x', encoding='utf-8') as output:
                output.write(payload)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"{report['supplied_scores']} scores; "
               f"{report['scores_with_blocked_input_in_declared_window']['count']} in windows with blocked inputs; "
               f"{report['scores_with_missing_input_in_declared_window']['count']} in windows with missing prices; "
               f"{report['percentile_rank_changes_after_excluding_ineligible_rows']['count']} eligible percentile ranks changed.")
    if compare_factors is not None:
        comparison = report['comparison']
        click.echo(f"Comparison: {comparison['rank_changes_on_common_universe']['count']} rank changes "
                   f"among {comparison['common_eligible_scores']} common eligible scores.")
    if json_out is not None:
        click.echo(f'Wrote {json_out}')
    else:
        click.echo('Use --json-out - for coverage counts and flagged dates/tickers. Window flags are not proof of contamination.')
