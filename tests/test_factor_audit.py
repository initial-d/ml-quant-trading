import json

from click.testing import CliRunner

from mlquant.cli.main import cli


D1, D2, D3 = '2026-01-01', '2026-01-02', '2026-01-03'


def fixture(tmp_path):
    prices, factors, compare = (tmp_path / name for name in ('quotes.csv', 'factors.csv', 'gpu.csv'))
    prices.write_text(
        'date,ticker,close,blocked\n'
        f'{D3},003,13,0\n{D1},001,10,0\n{D1},002,11,0\n{D1},003,12,0\n'
        f'{D2},001,10,1\n{D2},002,11,0\n{D3},001,11,0\n{D3},002,12,0\n'
    )
    factors.write_text(
        'date,ticker,value\n'
        f'{D2},001,9\n{D2},002,2\n{D3},001,3\n{D3},002,3\n{D3},003,8\n'
    )
    compare.write_text(
        'date,ticker,value\n'
        f'{D2},002,2\n{D3},001,2\n{D3},002,3\n{D3},003,\n'
    )
    return [
        'factor-audit', '--prices', str(prices), '--factors', str(factors),
        '--window', '2', '--compare-factors', str(compare),
    ]


def test_audit_counts_flags_and_ties(tmp_path):
    result = CliRunner().invoke(cli, fixture(tmp_path) + ['--json-out', '-'])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report['quote_rows'] == 8
    assert report['missing_quote_positions'] == 1
    assert report['supplied_scores'] == 5
    assert report['scores_on_ineligible_rows']['count'] == 1
    assert report['scores_with_blocked_input_in_declared_window'] == {
        'count': 2, 'first_10': [{'date': D2, 'ticker': '001'}, {'date': D3, 'ticker': '001'}],
    }
    assert report['scores_with_missing_input_in_declared_window']['first_10'] == [
        {'date': D3, 'ticker': '003'},
    ]
    assert report['percentile_rank_changes_after_excluding_ineligible_rows']['first_10'] == [
        {'date': D2, 'ticker': '002'},
    ]
    c = report['comparison']
    assert c['common_eligible_scores'] == 3
    assert c['rank_changes_on_common_universe']['count'] == 2
    assert c['primary_only_eligible_scores']['count'] == 1


def test_audit_rejects_duplicates_and_never_overwrites(tmp_path):
    args = fixture(tmp_path)
    prices = tmp_path / 'quotes.csv'
    original = prices.read_bytes()
    result = CliRunner().invoke(cli, args + ['--json-out', str(prices)])
    assert result.exit_code == 1
    assert prices.read_bytes() == original
    with prices.open('a') as output:
        output.write(f'{D1},002,11,0\n')
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 1
    assert 'duplicate' in result.output


def test_audit_missing_price_and_history(tmp_path):
    args = fixture(tmp_path)
    prices = tmp_path / 'quotes.csv'
    prices.write_text(prices.read_text().replace(f'{D1},001,10,0', f'{D1},001,,0'))
    factors = tmp_path / 'factors.csv'
    with factors.open('a') as output:
        output.write(f'{D1},001,0\n')
    result = CliRunner().invoke(cli, args + ['--json-out', '-'])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report['missing_quote_positions'] == 2
    assert report['insufficient_history_scores']['count'] == 1
    assert report['scores_on_ineligible_rows']['count'] == 2
    assert report['scores_with_missing_input_in_declared_window']['count'] == 3
