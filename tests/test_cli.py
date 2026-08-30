from __future__ import annotations

import json

import pytest
import yaml

from hedgefund.cli import (
    EXIT_BAD_INPUT,
    EXIT_OK,
    EXIT_RISK_HALT,
    main,
)


@pytest.fixture(scope="module")
def config_path(tmp_path_factory, config):
    path = tmp_path_factory.mktemp("cfg") / "fast.yaml"
    path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False))
    return str(path)


def test_validate_config(config_path, capsys):
    assert main(["-c", config_path, "validate-config"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["execution"]["mode"] == "paper"


def test_validate_config_rejects_a_bad_file(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("features:\n  lag: 0\n")
    assert main(["-c", str(bad), "validate-config"]) == EXIT_BAD_INPUT
    assert "lag must be >= 1" in capsys.readouterr().err


def test_missing_config_file_is_a_clean_failure(capsys):
    assert main(["-c", "nope.yaml", "validate-config"]) == EXIT_BAD_INPUT
    assert "not found" in capsys.readouterr().err


def test_research_command(config_path, capsys):
    assert main(["-c", config_path, "--no-cache", "research"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "folds" in out
    assert "daily rank IC" in out


def test_backtest_command_writes_artifacts(config_path, tmp_path, capsys):
    out_dir = tmp_path / "run"
    code = main(["-c", config_path, "--no-cache", "backtest", "--out", str(out_dir)])
    assert code in (EXIT_OK, EXIT_RISK_HALT)

    for name in ("equity.csv", "weights.csv", "fills.csv", "metrics.json", "folds.csv"):
        assert (out_dir / name).is_file(), name

    payload = json.loads((out_dir / "metrics.json").read_text())
    assert "sharpe" in payload["metrics"]
    assert payload["execution"]["orders_filled"] > 0
    assert "sharpe" in capsys.readouterr().out


def test_signals_command_reports_a_book_without_sending_it(config_path, capsys):
    assert main(["-c", config_path, "--no-cache", "signals", "--equity", "1000000"]) == EXIT_OK
    captured = capsys.readouterr()
    assert "target book as of" in captured.out
    assert "weight" in captured.out
    assert "nothing was sent to a broker" in captured.err


def test_unknown_command_is_rejected():
    with pytest.raises(SystemExit) as excinfo:
        main(["nonsense"])
    assert excinfo.value.code == 2


def test_plain_logs_flag_is_accepted(config_path):
    assert main(["-c", config_path, "--plain-logs", "validate-config"]) == EXIT_OK
