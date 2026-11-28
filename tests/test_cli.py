import json

import pytest

from conftest import clean
from tapeaudit.cli import main


def test_plan_prints_both_sample_sizes(capsys):
    assert main(["plan", "--pool", "12000", "--target-rate", "0.01", "--confidence", "0.95"]) == 0
    out = clean(capsys.readouterr().out)
    assert "n = 295 (hypergeometric, finite pool)" in out
    assert "n = 299 (binomial, Clopper-Pearson)" in out
    assert "fewer than 120 exception loans" in out
    assert "saves 4 loans" in out


def test_generate_run_report_round_trip(tmp_path, capsys):
    data = tmp_path / "data"
    assert main(["generate", "--seed", "3", "--out", str(data)]) == 0
    assert "planted defects:" in clean(capsys.readouterr().out)
    files = tmp_path / "files"
    code = main(
        [
            "run", "--tape", str(data / "tape.csv"), "--files", str(files),
            "--archive", str(data / "archive.jsonl"), "--n", "295",
            "--stratify", "originator", "--out", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    assert code == 0
    assert len(list(files.glob("*.json"))) == 295  # loan files only for sampled loans
    results = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert results["sampled"] == 295 and results["stratify"] == "originator"
    assert (tmp_path / "out" / "exceptions.csv").read_text(encoding="utf-8").startswith("loan_id,")
    capsys.readouterr()
    assert main(["report", "--results", str(tmp_path / "out" / "results.json")]) == 0
    out = clean(capsys.readouterr().out)
    assert "# Tape audit: agreed-upon procedures" in out
    assert "| **any field** |" in out
    assert "stratified by originator (4 strata)" in out


def test_run_reports_a_malformed_loan_file_without_a_traceback(tmp_path, capsys):
    tape = tmp_path / "tape.csv"
    tape.write_text("loan_id,fico\nLN1,700\n", encoding="utf-8")
    files = tmp_path / "files"
    files.mkdir()
    (files / "LN1.json").write_text('{"loan_id": "LN1"}', encoding="utf-8")
    code = main(["run", "--tape", str(tape), "--files", str(files), "--n", "1"])
    assert code == 2
    assert "error: " in capsys.readouterr().err


def test_run_reports_a_missing_loan_file_without_a_traceback(tmp_path):
    tape = tmp_path / "tape.csv"
    tape.write_text("loan_id,fico\nLN1,700\n", encoding="utf-8")
    files = tmp_path / "files"
    files.mkdir()
    with pytest.raises(SystemExit) as stop:
        main(["run", "--tape", str(tape), "--files", str(files), "--n", "1"])
    assert "error: no loan file for LN1" in str(stop.value)
