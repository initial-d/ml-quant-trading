"""Replay the saved 20-ETF cost grid against the interactive explorer output."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

METRICS = ("effective_costs_bps", "ann_return", "max_dd", "final_equity", "turnover")


def load_explorer_rows(path: Path) -> list[dict[str, object]]:
    html = path.read_text(encoding="utf-8")
    payload = html.split("const rows = ", 1)[1]
    rows, _ = json.JSONDecoder().raw_decode(payload)
    return rows


def replay_cost_grid(html_path: Path, csv_path: Path) -> dict[str, object]:
    rendered = load_explorer_rows(html_path)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        archived = list(csv.DictReader(stream))
    if len(rendered) != len(archived):
        raise ValueError(f"row count mismatch: explorer={len(rendered)} archived={len(archived)}")
    for index, (actual, expected) in enumerate(zip(rendered, archived)):
        if actual["strategy"] != expected["strategy"]:
            raise ValueError(
                f"row {index} strategy mismatch: {actual['strategy']!r} != {expected['strategy']!r}"
            )
        for metric in METRICS:
            left = float(actual[metric])
            right = float(expected[metric])
            if left != right:
                raise ValueError(f"row {index} {metric} mismatch: {left!r} != {right!r}")
    return {
        "rows": len(archived),
        "strategies": sorted({row["strategy"] for row in archived}),
        "metrics": list(METRICS),
        "matched": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--html", type=Path, default=Path("docs/explorer.html"), help="Explorer HTML file"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("docs/audits/etf20-20261213/cost_sensitivity.csv"),
        help="Archived cost grid CSV",
    )
    args = parser.parse_args()
    print(json.dumps(replay_cost_grid(args.html, args.csv), sort_keys=True))


if __name__ == "__main__":
    main()
