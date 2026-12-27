import pytest
import json
import sys
import statistics
from pathlib import Path

from click.testing import CliRunner

from scripts.benchmark_tensor_factors import (
    PROTOCOL_VERSION,
    _benchmark_row,
    _configure_threads,
    _environment_row,
    _environment_payload,
    _repository_state,
    _write_json_report,
    _devices,
    main,
)


def test_cpu_report_keeps_measured_samples(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.benchmark_tensor_factors._configure_threads", lambda *_: None)
    path = tmp_path / "run.json"
    result = CliRunner().invoke(
        main, ["--device", "cpu", "--n-dates", "30", "--n-stocks", "10",
               "--window", "5", "--repeat", "2", "--warmup", "1", "--json-out", str(path)]
    )
    assert result.exit_code == 0, result.exception
    rows = json.loads(path.read_text(encoding="utf-8"))["results"]
    assert len(rows) == 6
    for row in rows:
        samples = row["samples_seconds"]
        assert len(samples) == 2
        assert all(sample > 0 for sample in samples)
        assert row["mean_seconds"] == statistics.mean(samples)
        assert row["std_seconds"] == statistics.stdev(samples)


def test_explicit_unavailable_cuda_exits_unsuccessfully(tmp_path, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    path = tmp_path / "cuda.json"
    result = CliRunner().invoke(main, ["--device", "cuda", "--json-out", str(path)])
    assert result.exit_code == 1
    assert "CUDA requested but unavailable" in result.output
    assert not path.exists()


def test_explicit_unavailable_mps_exits_unsuccessfully(tmp_path, monkeypatch):
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)
    path = tmp_path / "mps.json"
    result = CliRunner().invoke(main, ["--device", "mps", "--json-out", str(path)])
    assert result.exit_code == 1
    assert "MPS requested but unavailable" in result.output
    assert not path.exists()


def test_auto_devices_include_available_mps(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    assert _devices("auto") == ["cpu", "mps"]


def test_benchmark_environment_row_escapes_pipes():
    row = _environment_row("Platform", "Linux | CI")

    assert "Linux \\| CI" in row


def test_benchmark_result_row_escapes_pipes():
    row = _benchmark_row("cpu|0", "ts_mean(close|adj,20)", 0.001, 0.0002, "1 | MB")

    assert "cpu\\|0" in row
    assert "ts_mean(close\\|adj,20)" in row
    assert "1 \\| MB" in row


def test_benchmark_protocol_version_is_explicit():
    assert PROTOCOL_VERSION == "v1"


def test_configure_threads_pins_both_pools(monkeypatch):
    calls = []
    monkeypatch.setattr("torch.set_num_threads", lambda value: calls.append(("intra", value)))
    monkeypatch.setattr("torch.set_num_interop_threads", lambda value: calls.append(("interop", value)))

    _configure_threads(4, 1)

    assert calls == [("intra", 4), ("interop", 1)]


@pytest.mark.parametrize("threads,interop_threads", [(0, 1), (1, 0), (-1, 1)])
def test_configure_threads_rejects_non_positive_counts(threads, interop_threads):
    with pytest.raises(ValueError, match="positive"):
        _configure_threads(threads, interop_threads)


def test_json_report_is_machine_readable(tmp_path: Path):
    output = tmp_path / "nested" / "benchmark.json"
    _write_json_report(
        output,
        {"protocol": "v1", "n_dates": 2},
        [{"device": "cpu", "case": "cs_rank", "mean_seconds": 0.1}],
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["environment"]["protocol"] == "v1"
    assert payload["results"][0]["case"] == "cs_rank"


def test_environment_preserves_command_and_checkout_state(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["scripts/benchmark_tensor_factors.py", "--json-out", "my run.json"])
    monkeypatch.setattr(
        "scripts.benchmark_tensor_factors._repository_state", lambda: ("a" * 40, True)
    )

    environment = _environment_payload(
        n_dates=30, n_stocks=10, window=5, repeat=2, warmup=1, seed=42
    )

    assert environment["repository_commit"] == "a" * 40
    assert environment["working_tree_dirty"] is True
    assert environment["command_argv"] == [
        sys.executable, "scripts/benchmark_tensor_factors.py", "--json-out", "my run.json"
    ]
    assert environment["working_directory"] == str(tmp_path)
    assert "my run.json" in environment["command"]


def test_repository_state_is_optional_when_git_is_unavailable(monkeypatch):
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr("scripts.benchmark_tensor_factors.subprocess.run", missing_git)
    assert _repository_state() == (None, None)
