import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from click.testing import CliRunner

import mlquant as mq
from mlquant.cli.main import cli
from mlquant.data.synthetic import SyntheticConfig, make_synthetic_panel
from mlquant.diagnostics import audit_features, screen
from mlquant.features import LEGACY_REGISTRY
from mlquant.study_report import render
from scripts.benchmark_research import fixture, operator


def panel():
    return make_synthetic_panel(
        SyntheticConfig(n_dates=150, n_stocks=12, halt_prob=0.02, annual_vol=0.6)
    )


def csv_file(tmp_path):
    p = panel()
    t, n = np.where(p.mask.numpy())
    frame = pd.DataFrame(
        {
            "date": p.dates[t],
            "ticker": p.stocks[n],
            **{
                k: getattr(p, k)[t, n].numpy()
                for k in [
                    "open",
                    "high",
                    "low",
                    "close",
                    "vwap",
                    "volume",
                    "limit_up",
                    "limit_down",
                ]
            },
        }
    )
    file = tmp_path / "data.csv"
    frame.iloc[::-1].to_csv(file, index=False)
    return file


def test_ingest(tmp_path):
    file = csv_file(tmp_path)
    actual = mq.read_csv(file)
    expected = panel()
    assert np.array_equal(actual.stocks, expected.stocks)
    assert torch.equal(actual.mask, expected.mask)
    assert torch.equal(actual.close[actual.mask], expected.close[actual.mask])
    s = file.read_text()
    file.write_text(s + s.splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        mq.read_csv(file)
    file.write_text(s.replace("volume", "unknown"))
    with pytest.raises(ValueError, match="volume"):
        mq.read_csv(file)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_tiles_and_offload(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("no MPS")
    p = panel()
    expected = mq.factors(p)
    actual = mq.factors(p, device=device, block_size=5, offload=True)
    torch.testing.assert_close(actual.mask, expected.mask)
    torch.testing.assert_close(actual.values, expected.values, rtol=1e-4, atol=1e-5)
    assert actual.values.device.type == "cpu"


def test_registered_and_inference():
    p = panel()
    batch = mq.factors(p, ["original_001", "volatility", "momentum"])
    assert batch.values.shape == (150, 12, 3)
    rows = mq.evaluate(batch, horizon=5)
    assert len(rows) == 6 and all(r["lag"] >= 4 for r in rows)
    assert all(r["q_by"] is None or r["q_by"] >= r["p"] - 1e-12 for r in rows)
    assert all(r["dates"] <= 145 for r in rows)
    with pytest.raises(ValueError, match="unique"):
        mq.factors(p, ["x"])


def test_prefix_detects_lookahead(monkeypatch):
    def leak(p):
        return torch.roll(p.close, -1, 0), p.mask

    monkeypatch.setitem(LEGACY_REGISTRY, "leak", leak)
    p = panel()
    options = dict(names=["leak"], limit_pct=0.098)
    checks = audit_features(mq.factors(p, **options), options)
    assert all(v["value_changes"] > 0 for v in checks["prefix_checks"])


def test_selection_does_not_use_future():
    p = panel()
    b = mq.factors(p)
    x = b.values.clone()
    x[60:] = torch.nan
    assert screen(b, 60, 1)[1] == screen(replace(b, values=x), 60, 1)[1]


@pytest.mark.parametrize("name", ["research", "audit"])
def test_workflow(tmp_path, name):
    folder = tmp_path / name
    args = [name, "--data", str(csv_file(tmp_path)), "--output-dir", str(folder)]
    if name == "research":
        args.extend(["--epochs", "1", "--top-k", "1", "--test-dates", "18"])
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads((folder / "report.json").read_text())
    assert report["source"]["category"] == "user CSV"
    assert len(report["scenarios"]) == 4
    assert report["scenarios"][0]["fees"] == 0
    assert report["scenarios"][1]["fees"] > 0
    assert all(c["value_changes"] == 0 for c in report["checks"]["prefix_checks"])
    if name == "research":
        training = report["training"]
        assert training["row_offset"] == 50 and len(training["features"]) == 1
        for fold in training["folds"]:
            assert fold["last_validation_label_row"] < fold["test_start"]
    else:
        assert report["training"] is None
    assert "Download run JSON" in (folder / "index.html").read_text()
    assert CliRunner().invoke(cli, args).exit_code != 0


def test_safety():
    assert CliRunner().invoke(cli, ["audit"]).exit_code != 0
    assert "</script><script>" not in render({"command": "</script><script>"})


@pytest.mark.parametrize("kind", ["mean", "std", "rank"])
def test_operator(kind):
    x = fixture(42, 8)
    a = operator("pandas", kind, x, "cpu")()
    b = operator("mlquant", kind, x, "cpu")()
    offset = 0 if kind == "rank" else 19
    np.testing.assert_allclose(a[offset:], b[offset:], atol=2e-5, rtol=1e-5)


def test_registered_matches_existing_engine():
    from mlquant.features import compute_legacy_set, limit_move_mask

    p = panel()
    names = ("original_001", "original_006", "best_001")
    batch = mq.factors(p, names)
    mask = limit_move_mask(p, limit_pct=0.098)
    values, valid, _ = compute_legacy_set(replace(p, mask=mask), names=names)
    ok = valid & mask
    assert torch.equal(batch.mask.all(2), ok)
    torch.testing.assert_close(batch.values[ok], values[ok])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_ewma_preserves_reference():
    from mlquant.features import ewma

    p = panel()
    ref = ewma(p.close, p.mask, 0.07)
    values, mask = ewma(p.close.to("mps"), p.mask.to("mps"), 0.07)
    assert values.device.type == "mps"
    torch.testing.assert_close(values.cpu(), ref[0], atol=0, rtol=0)
    assert torch.equal(mask.cpu(), ref[1])
