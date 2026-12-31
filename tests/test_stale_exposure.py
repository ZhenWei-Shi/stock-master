"""Only a stale, otherwise verified independent book can be quarantined."""
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.session_research import __main__ as job, risk
from src.session_research.market import ET

NOW = datetime(2026, 12, 22, 21, 45, tzinfo=ET)
DAY = NOW.date()
PRIOR = "2026-12-18"
PAPER = "https://paper-api.alpaca.markets"
CAPTURE = f"{DAY}T17:15:00-05:00"


def store(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(item).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def archive(tmp_path, cutoff=PRIOR, fault=None):
    local = tmp_path / ".local"
    folder = local / "stock-windows" / str(DAY) / "audit_close"
    status = dict(mode="local_paper", rules_hash=risk.INDEPENDENT_RULES, initialized=True,
                  closes=[{"session": cutoff}], books={
                      code: dict(code=code, last_close=cutoff, positions={"XLP": 3, "XLE": 1} if code == "B" else {})
                      for code in risk.INDEPENDENT})
    store(local / "stock-audit/account-binding.json", {"old_account_id": "a", "new_friestrader_account_id": "b"})
    fries = dict(captured_at_utc=CAPTURE, endpoint=PAPER, account_id="b", positions=[{"symbol": "XYZ", "qty": "3"}],
                 calendar=[dict(date=str(DAY + timedelta(days=i)), open="09:30", close="16:00") for i in (-1, 0, 1, 2)])
    audit = dict(read_only=True, captured_at_utc=CAPTURE, alpaca=dict(endpoint=PAPER, account={"id": "a"},
                 positions=[{"symbol": "TLT270122P00079500", "qty": "-1"}, {"symbol": "ABC", "qty": "2"}]),
                 files={"claude_fund_book.json": {"data": {"shares": {"BIL": 1.0}}},
                        "etf_momentum_book.json": {"data": {"holdings": {"XLE": 1.0}}},
                        "options_shadow.json": {"data": []}})
    if fault:
        fault(status, fries, audit)
    paths = {"audit": local / "stock-audit/snapshot-20261222T221500Z.json",
             "fries": local / "friestrader/account-20261222T221500Z.json", "status": folder / "status.out"}
    steps = {}
    for key, value in (("audit", audit), ("fries", fries), ("status", status)):
        p = paths[key]
        steps[key] = dict(state="ok", files={p.relative_to(tmp_path).as_posix(): store(p, value)})
    store(folder / "receipt.json", dict(date_et=str(DAY), phase="audit_close", state="completed",
                                       ended_utc=CAPTURE, steps=steps))
    store(local / "stock-audit/close-20261222/pair-status.json",
          dict(rule="put-pair-v1", report_day=str(DAY),
               last=dict(day=str(DAY), slot="15:30", observed=f"{DAY}T15:30:01-05:00", gaps={},
                         arms={k: {"position": None} for k in ("fixed_tlt", "scan")})))
    return local, paths


def test_missing_close_excludes_only_unverified_symbols(tmp_path):
    local, _ = archive(tmp_path)
    symbols, strikes, issues = risk.exposure(local, DAY)
    assert symbols == {"TLT", "SPY", "SSO", "BIL", "ABC", "XYZ", "XLE"}
    assert strikes["TLT"]["paper-TLT270122P00079500"] == 79.5
    assert len(issues) == 1 and all(k in issues[0] for k in ("excluded", PRIOR, str(DAY), "XLP", "XLE"))


def test_current_close_retains_all_verified_exposures(tmp_path):
    local, _ = archive(tmp_path, cutoff=str(DAY))
    symbols, _, issues = risk.exposure(local, DAY)
    assert "XLP" in symbols and not issues


@pytest.mark.parametrize("fault", [
    lambda s, f, a: s.update(mode="live"),
    lambda s, f, a: s.update(rules_hash="incompatible"),
    lambda s, f, a: s["books"].pop("B"),
    lambda s, f, a: s["books"]["B"].update(code="A"),
    lambda s, f, a: s["books"]["B"].update(last_close=str(DAY)),
    lambda s, f, a: s["books"]["B"]["positions"].update(XLP=-1),
    lambda s, f, a: f.update(account_id="a"),
    lambda s, f, a: f.update(captured_at_utc=f"{PRIOR}T17:15:00-05:00"),
    lambda s, f, a: a["alpaca"]["account"].update(id="other"),
])
def test_wrong_snapshot_is_not_just_stale(tmp_path, fault):
    local, _ = archive(tmp_path, fault=fault)
    with pytest.raises(ValueError):
        risk.exposure(local, DAY)


def test_future_date_is_not_stale(tmp_path):
    local, _ = archive(tmp_path, cutoff="2026-12-23")
    with pytest.raises(ValueError):
        risk.exposure(local, DAY)


@pytest.mark.parametrize("file", ["fries", "audit", "status"])
def test_invalid_hash_or_missing_file_stops_before_any_quote(tmp_path, file):
    local, paths = archive(tmp_path)
    paths[file].write_bytes(b"{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        risk.exposure(local, DAY)
    paths[file].unlink()
    with pytest.raises(FileNotFoundError):
        risk.exposure(local, DAY)


def test_night_report_partial_even_with_all_prices_and_issue_is_not_repeated(tmp_path, monkeypatch):
    local, _ = archive(tmp_path)
    row = dict(t=f"{DAY}T00:00:00-05:00", o=100, h=100, l=100, c=100, v=100)
    market = SimpleNamespace(
        daily=lambda symbols, *_: {s: [row] for s in symbols},
        get=lambda _, symbols, **kw: {"trades": {
            s: {"t": NOW.isoformat(), "p": 79 if s == "TLT" else 100} for s in symbols}})
    monkeypatch.setattr(job, "Market", lambda: market)
    first = job.run("night", local, NOW)
    assert first["status"] == "partial" and first["fresh"] == first["monitored"] == 7
    assert first["new_issues"] == first["issues"] and "XLP" in first["new_issues"][0]
    assert first["new_alerts"] == ["TLT"] and first["prices"]["TLT"]["short_put_at_or_below"]
    assert "XLP" not in json.loads(Path(first["path"]).read_bytes())["prices"]
    second = job.run("night", local, NOW + timedelta(minutes=1))
    assert second["status"] == "already_recorded" and second["prior_status"] == "partial"
    assert second["path"] == first["path"]
    assert not second["new_issues"] and not second["new_alerts"]
