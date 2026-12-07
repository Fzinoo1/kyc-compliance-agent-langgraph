"""CLI round trip over a real SQLite checkpoint file, in a temp dir, with a scripted model."""

import os

from kyc_agent import cli
from tests.conftest import script_for, scripted


def test_run_status_review_round_trip(low_risk_case, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KYC_CHECKPOINT_DB", str(tmp_path / "cp.sqlite"))
    llm = scripted(script_for(low_risk_case, draft_text="Memo body"))
    monkeypatch.setattr(cli, "get_llm", lambda: llm)
    (tmp_path / "case.json").write_text(__import__("json").dumps(low_risk_case))

    cli.main(["run", "case.json"])
    out = capsys.readouterr().out
    assert "awaiting_review" in out and "Memo body" in out and "Paused before: human_review" in out

    cli.main(["status", low_risk_case["case_id"]])
    assert "Risk: low" in capsys.readouterr().out

    cli.main(["review", low_risk_case["case_id"], "--approve", "--by", "A. Reviewer"])
    assert "Approved" in capsys.readouterr().out
    assert os.path.exists(tmp_path / "output" / f"{low_risk_case['case_id']}.md")


def test_rerun_refuses_then_fresh_restarts(low_risk_case, tmp_path, monkeypatch, capsys):
    import pytest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KYC_CHECKPOINT_DB", str(tmp_path / "cp.sqlite"))
    monkeypatch.setattr(cli, "get_llm", lambda: scripted(script_for(low_risk_case) * 2))
    (tmp_path / "case.json").write_text(__import__("json").dumps(low_risk_case))

    cli.main(["run", "case.json"])
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "case.json"])  # same case id, paused run exists
    assert e.value.code == 2 and "already has a run" in capsys.readouterr().err

    cli.main(["run", "case.json", "--fresh"])  # discards and restarts cleanly
    out = capsys.readouterr().out
    assert "revision=1" in out and "Paused before: human_review" in out
