from pathlib import Path

from scripts.replay_archived_cost_grid import replay_cost_grid


def test_archived_cost_grid_matches_explorer():
    root = Path(__file__).resolve().parents[1]
    report = replay_cost_grid(
        root / "docs/explorer.html",
        root / "docs/audits/etf20-20261213/cost_sensitivity.csv",
    )
    assert report["matched"] is True
    assert report["rows"] == 12
