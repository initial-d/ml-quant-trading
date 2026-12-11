import json
from pathlib import Path

import numpy as np
import torch
import pytest
from click.testing import CliRunner

from mlquant.cli.main import (
    _write_backtest_summary,
    cli,
    cmd_backtest,
    cmd_features,
    cmd_gen_data,
    cmd_portfolio,
    cmd_train,
)


def test_demo_runs_pipeline_stages_in_order(monkeypatch, tmp_path):
    config = tmp_path / "small.yaml"
    config.write_text("seed: 42\n", encoding="utf-8")
    calls = []

    for command in (cmd_gen_data, cmd_features, cmd_train, cmd_portfolio, cmd_backtest):
        name = command.name

        def callback(config_path, stage=name, **kwargs):
            calls.append((stage, config_path))

        monkeypatch.setattr(command, "callback", callback)

    result = CliRunner().invoke(cli, ["demo", "--config", str(config)])

    assert result.exit_code == 0
    assert [stage for stage, _ in calls] == [
        "gen-data",
        "features",
        "train",
        "portfolio",
        "backtest",
    ]
    assert all(path == str(config) for _, path in calls)
    assert "Demo complete" in result.output
    assert "https://github.com/initial-d/ml-quant-trading" in result.output
    assert "reproduction_report.yml" in result.output
    assert "consider starring" in result.output


def test_demo_is_visible_in_cli_help():
    result = CliRunner().invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "demo" in result.output


def test_demo_uses_packaged_config_outside_repository(monkeypatch, tmp_path):
    calls = []

    for command in (cmd_gen_data, cmd_features, cmd_train, cmd_portfolio, cmd_backtest):
        name = command.name

        def callback(config_path, stage=name, **kwargs):
            calls.append((stage, config_path, Path(config_path).read_text(encoding="utf-8")))

        monkeypatch.setattr(command, "callback", callback)

    with CliRunner().isolated_filesystem(temp_dir=tmp_path):
        result = CliRunner().invoke(cli, ["demo"])

    assert result.exit_code == 0
    assert len(calls) == 5
    assert all(Path(path).name == "small.yaml" for _, path, _ in calls)
    assert all("n_stocks:     200" in content for _, _, content in calls)
    assert "Using packaged default config" in result.output


def test_packaged_demo_config_matches_repository_config():
    packaged = Path(__file__).parents[1] / "src" / "mlquant" / "configs" / "small.yaml"
    repository = Path(__file__).parents[1] / "configs" / "small.yaml"

    assert packaged.read_text(encoding="utf-8") == repository.read_text(encoding="utf-8")


def test_backtest_summary_is_shareable_and_strict_json(tmp_path):
    markdown_path, json_path = _write_backtest_summary(
        tmp_path,
        {"sharpe": 1.25, "sortino": float("inf"), "n_periods": 500},
        config_path="configs/small.yaml",
        costs_bps=5.0,
    )

    payload = json.loads(
        json_path.read_text(encoding="utf-8"),
        parse_constant=lambda value: 1 / 0,
    )
    assert payload["metrics"]["sharpe"] == 1.25
    assert payload["metrics"]["sortino"] is None
    assert payload["costs_bps"] == 5.0
    assert payload["repository"] == "https://github.com/initial-d/ml-quant-trading"
    assert payload["reproduction_report"].endswith("reproduction_report.yml")

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "| `sharpe` | 1.250000 |" in markdown
    assert "| `sortino` | n/a |" in markdown
    assert "not investment advice" in markdown
    assert "https://github.com/initial-d/ml-quant-trading" in markdown
    assert "open the report form" in markdown


def test_backtest_needs_predictions_for_weights_bound_to_them(tmp_path):
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        Path("tiny.yaml").write_text(TINY_CONFIG, encoding="utf-8")
        result = runner.invoke(cli, ["gen-data", "--config", "tiny.yaml"])
        assert result.exit_code == 0, result.output
        art = Path("artifacts/tiny")
        weights = torch.zeros(120, 20)
        torch.save({"weights": weights, "predictions_sha256": "a" * 64}, art / "weights.pt")

        assert not (art / "predictions.pt").exists()
        result = runner.invoke(cli, ["backtest", "--config", "tiny.yaml"])
        assert result.exit_code == 1
        assert "predictions.pt is missing" in result.output
        assert not (art / "summary.json").exists()

        torch.save({"weights": weights}, art / "weights.pt")
        result = runner.invoke(cli, ["backtest", "--config", "tiny.yaml"])
        assert result.exit_code == 0, result.output
        assert (art / "summary.json").is_file()


TINY_CONFIG = """\
seed: 7
artifacts_dir: artifacts/tiny
limit_pct: 0.098
costs_bps: 5.0
cov_lookback: 20
train_frac: 0.6
hidden: 8
synthetic:
  n_stocks: 20
  n_dates: 120
  seed: 7
train:
  epochs: 1
  batch_size: 256
  save_dir: artifacts/tiny/checkpoints
portfolio:
  risk_aversion: 5.0
  weight_cap: 0.2
  long_only: true
  solver: SCS
"""


@pytest.mark.parametrize("train_options", [[], ["--walk-forward"]])
def test_training_rejects_features_from_a_different_panel(tmp_path, train_options):
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        config = Path("tiny.yaml")
        config.write_text(TINY_CONFIG, encoding="utf-8")
        for stage in ("gen-data", "features"):
            result = runner.invoke(cli, [stage, "--config", str(config)])
            assert result.exit_code == 0, result.output

        config.write_text(TINY_CONFIG.replace("  seed: 7", "  seed: 8"), encoding="utf-8")
        result = runner.invoke(cli, ["gen-data", "--config", str(config)])
        assert result.exit_code == 0, result.output

        result = runner.invoke(cli, ["train", "--config", str(config), *train_options])
        assert result.exit_code == 1
        assert "Rerun mlquant features" in result.output
        assert not Path("artifacts/tiny/predictions.pt").exists()


def test_portfolio_excludes_missing_single_split_forecasts(tmp_path, monkeypatch):
    from mlquant.portfolio.markowitz import MarkowitzOptimizer

    # Give every eligible asset weight so optimizer behavior cannot hide a mask regression.
    monkeypatch.setattr(MarkowitzOptimizer, "solve", lambda self, scores, history:
                        np.full(scores.size, 1 / scores.size))
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        Path("tiny.yaml").write_text(TINY_CONFIG, encoding="utf-8")
        result = runner.invoke(cli, ["gen-data", "--config", "tiny.yaml"])
        assert result.exit_code == 0, result.output
        art = Path("artifacts/tiny")
        panel = torch.load(art / "panel.pt", weights_only=False)
        row = 72
        missing, valid = panel["mask"][row].nonzero().flatten()[:2].tolist()

        mask = torch.ones(120, 20, dtype=torch.bool)
        mask[row, missing] = False
        torch.save({"factors": torch.ones(120, 20, 2), "mask": mask}, art / "features.pt")
        for stage in ("train", "portfolio"):
            result = runner.invoke(cli, [stage, "--config", "tiny.yaml"])
            assert result.exit_code == 0, result.output

        weights = torch.load(art / "weights.pt", weights_only=False)["weights"]
        assert weights[row, missing] == 0
        assert weights[row, valid] > 0
        blob = torch.load(art / "predictions.pt", weights_only=False)
        assert not blob["prediction_mask"][:row].any()
        assert blob["pred"][row, missing] == 0


@pytest.mark.parametrize("backend", ["unfold", "linear"])
def test_pipeline_scores_only_the_out_of_sample_window(tmp_path, backend):
    import torch

    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        Path("tiny.yaml").write_text(TINY_CONFIG + f"rolling_backend: {backend}\n", encoding="utf-8")
        result = runner.invoke(cli, ["demo", "--config", "tiny.yaml"])
        assert result.exit_code == 0, result.output

        art = Path("artifacts/tiny")
        features = torch.load(art / "features.pt", weights_only=False)
        assert features["rolling_backend"] == backend
        pred = torch.load(art / "predictions.pt", weights_only=False)
        oos = pred["oos_start"]
        assert oos == 72
        assert not pred["pred"][:oos].any()

        weights = torch.load(art / "weights.pt", weights_only=False)["weights"]
        assert not weights[:oos].any()
        assert weights[oos:].abs().sum() > 0

        summary = json.loads((art / "summary.json").read_text(encoding="utf-8"))
        evaluation = summary["evaluation"]
        assert evaluation["n_train_dates"] == oos
        assert evaluation["n_oos_dates"] == 120 - oos
        assert evaluation["train_end"] < evaluation["oos_start"]
        assert summary["metrics"]["n_periods"] == 120 - oos
        assert "out-of-sample window" in (art / "summary.md").read_text(encoding="utf-8")


def test_invalid_train_frac_is_rejected(tmp_path):
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        Path("bad.yaml").write_text(TINY_CONFIG.replace("train_frac: 0.6", "train_frac: 1.5"),
                                    encoding="utf-8")
        result = runner.invoke(cli, ["demo", "--config", "bad.yaml"])
        assert result.exit_code != 0
        assert "train_frac" in result.output


def test_features_compute_factors_on_the_limit_masked_panel(monkeypatch, tmp_path):
    """Mask-first: ``features`` must hand factor code a panel whose mask already
    excludes limit days, not filter the factor output afterwards."""
    import mlquant.cli.main as cli_main
    from mlquant.features.bias import limit_move_mask

    seen = {}
    real = cli_main.compute_legacy_set

    def spy(panel, **kwargs):
        seen["mask"] = panel.mask.clone()
        return real(panel, names=("alpha_001", "stock_001"), **kwargs)

    monkeypatch.setattr(cli_main, "compute_legacy_set", spy)
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        Path("tiny.yaml").write_text(TINY_CONFIG, encoding="utf-8")
        assert runner.invoke(cli, ["gen-data", "--config", "tiny.yaml"]).exit_code == 0
        result = runner.invoke(cli, ["features", "--config", "tiny.yaml"])
        assert result.exit_code == 0, result.output

        panel = cli_main._load_panel(Path("artifacts/tiny"))
        assert torch.equal(seen["mask"], limit_move_mask(panel, limit_pct=0.098))


@pytest.mark.parametrize("config_backend,options,expected", [
    (None, [], "unfold"),
    ("linear", [], "linear"),
    ("linear", ["--rolling-backend", "unfold"], "unfold"),
    ("unfold", ["--rolling-backend", "linear"], "linear"),
])
def test_cli_backend_precedence_provenance_and_mask_first(
    monkeypatch, tmp_path, config_backend, options, expected,
):
    import mlquant.cli.main as cli_main
    from mlquant.features.bias import limit_move_mask

    seen = {}
    real = cli_main.compute_legacy_set

    def spy(panel, **kwargs):
        seen["backend"], seen["mask"] = kwargs["rolling_backend"], panel.mask.clone()
        return real(panel, names=("stock_001",), **kwargs)

    monkeypatch.setattr(cli_main, "compute_legacy_set", spy)
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        config = TINY_CONFIG
        if config_backend is not None:
            config += f"rolling_backend: {config_backend}\n"
        Path("tiny.yaml").write_text(config, encoding="utf-8")
        assert runner.invoke(cli, ["gen-data", "--config", "tiny.yaml"]).exit_code == 0
        result = runner.invoke(cli, ["features", "--config", "tiny.yaml", *options])
        assert result.exit_code == 0, result.output
        blob = torch.load("artifacts/tiny/features.pt", weights_only=False)
        assert seen["backend"] == blob["rolling_backend"] == expected
        panel = cli_main._load_panel(Path("artifacts/tiny"))
        assert torch.equal(seen["mask"], limit_move_mask(panel, limit_pct=0.098))
        assert blob["factors"].shape == (120, 20, 1)


def test_invalid_config_backend_is_reported_before_loading_panel(tmp_path):
    config = tmp_path / "bad.yaml"
    config.write_text("rolling_backend: auto\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["features", "--config", str(config)])
    assert result.exit_code == 2
    assert "rolling_backend must be" in result.output


def test_portfolio_and_backtest_survive_zero_filled_halts(tmp_path):
    """A held stock that halts (close zero-filled by loaders) must not book
    -100 % or an astronomical rebound in the backtest."""
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        Path("tiny.yaml").write_text(TINY_CONFIG, encoding="utf-8")
        assert runner.invoke(cli, ["demo", "--config", "tiny.yaml"]).exit_code == 0
        art = Path("artifacts/tiny")

        weights = torch.load(art / "weights.pt", weights_only=False)["weights"]
        oos = torch.load(art / "predictions.pt", weights_only=False)["oos_start"]
        t, stock = oos + 5, int(weights[oos + 5].argmax())
        assert weights[t, stock] > 0

        blob = torch.load(art / "panel.pt", weights_only=False)
        for key in ("last_close", "limit_up", "limit_down"):
            blob[key] = None
        blob["close"][t + 1:t + 3, stock] = 0.0
        blob["mask"][t + 1:t + 3, stock] = False
        torch.save(blob, art / "panel.pt")

        result = runner.invoke(cli, ["backtest", "--config", "tiny.yaml"])
        assert result.exit_code == 0, result.output
        summary = json.loads((art / "summary.json").read_text(encoding="utf-8"))
        assert summary["metrics"]["max_dd"] < 0.5
        assert abs(summary["metrics"]["ann_return"]) < 10.0
