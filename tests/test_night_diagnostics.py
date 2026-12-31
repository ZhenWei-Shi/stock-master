"""A failed observation must not look like a business receipt."""
from datetime import datetime
import json
import sys
from urllib.error import HTTPError

import pytest

from src.session_research import __main__ as night
from src.session_research.market import ET


@pytest.mark.parametrize("error,code", [
    (HTTPError("private_url", 401, "private_error", {}, None), "auth_rejected"),
    (HTTPError("private_url", 503, "private_error", {}, None), "market_error"),
    (FileNotFoundError("private_name"), "missing_input"),
    (ValueError("private_detail"), "verification_failed"),
    (RuntimeError("private_error"), "unexpected_error"),
])
def test_diagnostic_is_redacted_immutable_and_not_a_risk_receipt(tmp_path, error, code):
    now = datetime(2026, 12, 9, 21, 45, 2, tzinfo=ET)
    local = tmp_path.resolve()
    result = night._night_failure(local, now, error)
    assert result["reason"] == code and result["diagnostic_saved"]
    base = local / "extended-session-watch"
    f = base / "failures/2026-12-09/20261209T214502-0500.json"
    b = f.read_bytes()
    assert json.loads(b) == dict(observed_at=now.isoformat(), mode="night", status="failed", reason=code)
    assert not night._night_failure(local, now, ValueError())["diagnostic_saved"]
    assert f.read_bytes() == b and not (base / "risk").exists()


def test_pair_check_does_not_request_market_or_schedule(monkeypatch, tmp_path, capsys):
    def forbidden(*args):
        raise AssertionError("unexpected business call")
    monkeypatch.setattr(night, "run", forbidden)
    monkeypatch.setattr(sys, "argv", ["monitor", "pair-check", "--day", "2026-12-09",
                                      "--close", "13:00", "--local", str(tmp_path)])
    assert night.main() == 2
    assert json.loads(capsys.readouterr().out)["status"] == "unavailable"
    assert list(tmp_path.iterdir()) == []


def test_missing_inputs_leave_only_failure_evidence(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["monitor", "night", "--local", str(tmp_path)])
    assert night.main() == 3
    out = json.loads(capsys.readouterr().out)
    assert out["diagnostic_saved"] and out["status"] == "failed"
    assert not (tmp_path / "extended-session-watch/risk").exists()
