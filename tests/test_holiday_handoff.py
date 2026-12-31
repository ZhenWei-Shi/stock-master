"""Real calendar reader and night entry point, with synthetic, bound, post-cutover receipts."""
from datetime import date, datetime, time, timedelta, timezone
from types import SimpleNamespace

import pytest

from src.session_research import __main__ as job, inputs, risk
from src.session_research.market import ET
from tests.test_retired_session import retired
from tests.test_stale_exposure import DAY, PRIOR, archive, store


def week(tmp_path, prior="2026-12-31", close="16:00", *, extra=(), omit=()):
    local, sample = retired(tmp_path)
    day = date.fromisoformat(prior)
    friday = day + timedelta(days=1)
    capture = prior + "T22:16:00Z"
    state = inputs.read(sample)
    state.update(captured_at_utc=capture, clock={"timestamp": capture}, calendar=[
        dict(date=str(day + timedelta(days=d)), open="09:30", close=close if d == 0 else "16:00")
        for d in (-1, 0, 4, 5, *extra) if d not in omit])
    path = sample.with_name(day.strftime("account-%Y%m%dT221600Z-research.json"))
    manifest = local / "stock-windows" / prior / "audit_close/receipt.json"
    store(manifest, dict(date_et=prior, phase="audit_close", state="completed", ended_utc=prior + "T22:17:01Z",
                         steps={"fries": dict(state="ok", files={path.relative_to(tmp_path).as_posix(): store(path, state)})}))
    skip = local / "stock-windows" / str(friday) / "audit_close/receipt.json"
    store(skip, dict(version=1, date_et=str(friday), state="holiday_skip", phase="audit_close", steps={},
                     previous_session=None, started_utc=f"{friday}T22:15:01Z", ended_utc=f"{friday}T22:15:02Z"))
    return local, manifest, skip, day


@pytest.mark.parametrize("prior,close", [("2026-12-24", "13:00"), ("2026-12-31", "16:00")])
def test_holiday_entire_first_night_and_premarket(tmp_path, monkeypatch, prior, close):
    local, _, _, day = week(tmp_path, prior, close)
    target = day + timedelta(days=4)
    expected = time.fromisoformat(close)
    calls = []

    def holdings(folder, previous, closing):
        calls.append((previous, closing))
        assert folder == local and previous == day and closing == expected
        return {"TLT"}, {"TLT": {"pair-fixed_tlt": 77.5, "pair-scan": 77.5}}, []

    def daily(symbols, previous, closing):
        assert previous == day and closing == expected
        return {"TLT": [dict(t=prior+"T00:00:00-05:00", o=78, h=79, l=77, c=78, v=10)]}

    client = SimpleNamespace(daily=daily)
    monkeypatch.setattr(job, "Market", lambda: client)
    monkeypatch.setattr(risk, "exposure", holdings)
    holiday = datetime.combine(day + timedelta(days=1), time(17, 45), ET)
    assert job.run("close", local, holiday)["status"] == "holiday"
    assert job.run("night", local, holiday - timedelta(hours=20))["status"] == "outside_session"
    for hour in (21, 0, 3, 6, 8):
        now = datetime.combine(target - timedelta(days=int(hour == 21)), time(hour, 45), ET)
        client.get = lambda *a, **kw: {"trades": {"TLT": {"t": now.isoformat(), "p": 78}}}
        row = job.run("night", local, now)
        assert row["status"] == "checked" and row["fresh"] == 1 and row["previous"] == prior
        assert row["trade_date"] == str(target) and row["session"] == ("pre" if hour in (6, 8) else "overnight")
        assert inputs.schedule(local, now.astimezone(timezone.utc))[day][1] == expected
    assert len(calls) == 5


@pytest.mark.parametrize("change", [
    dict(date_et="2026-12-31"), dict(phase="fries_a"), dict(version=True),
    dict(state="running"), dict(state="partial"), dict(steps={"status": {}}),
    dict(previous_session="2026-12-31"), dict(paired={"state": "ok"}),
    dict(ended_utc="2027-01-01T22:14:00Z"), dict(started_utc="2027-01-01T22:14:59Z"),
    dict(ended_utc="2027-01-02T22:17:00Z"), dict(ended_utc=None),
])
def test_inconsistent_skip_stops_before_older_close(tmp_path, change):
    local, _, skip, _ = week(tmp_path)
    store(skip, {**inputs.read(skip), **change})
    with pytest.raises(ValueError, match="holiday"):
        inputs.schedule(local, datetime(2027, 1, 3, 21, 45, tzinfo=ET))


@pytest.mark.parametrize("fault", ["unfinished_skip", "no_claim", "missing_trade", "corrupt", "fake_skip",
                                   "future", "calendar_omits_open", "calendar_opens_holiday", "wrong_close"])
def test_only_skip_confirmed_holidays(tmp_path, fault):
    local, trade, skip, _ = week(tmp_path, extra=(1,) if fault == "calendar_opens_holiday" else (),
                                  omit=(4,) if fault == "calendar_omits_open" else (),
                                  close="13:00" if fault == "wrong_close" else "16:00")
    when = datetime(2027, 1, 4, 8, 45, tzinfo=ET)
    if fault == "unfinished_skip":
        skip.unlink()
    elif fault == "no_claim":
        skip.unlink()
        skip.parent.rmdir()
        assert when.date() in inputs.schedule(local, when)
        return
    elif fault == "missing_trade":
        trade.unlink()
    elif fault == "corrupt":
        trade.write_bytes(b"{")
    elif fault == "fake_skip":
        store(trade, dict(inputs.read(skip), date_et="2026-12-31"))
    elif fault == "future":
        when = datetime(2026, 12, 31, 17, 15, tzinfo=ET)
    with pytest.raises(ValueError):
        inputs.schedule(local, when)


def test_after_holiday_new_trading_day_must_have_own_close(tmp_path):
    local, _, _, _ = week(tmp_path)
    # Thursday is still within five days. It cannot cover a missing Monday close.
    with pytest.raises(ValueError, match="required trading-day close"):
        inputs.schedule(local, datetime(2027, 1, 4, 21, 45, tzinfo=ET))


@pytest.mark.parametrize("change", [
    lambda s: s.update(mode="live"), lambda s: s.update(initialized=False),
    lambda s: s.update(rules_hash="other"), lambda s: s["books"].pop("B"),
    lambda s: s["books"]["B"].update(code="A"), lambda s: s["books"]["B"].pop("last_close"),
    lambda s: s["books"]["B"].update(last_close="2026-12-23"),
    lambda s: s["books"]["B"].update(positions={"TLT": True}),
])
def test_current_date_does_not_bypass_book_integrity(tmp_path, change):
    local, _ = archive(tmp_path, cutoff=str(DAY), fault=lambda status, *_: change(status))
    with pytest.raises(ValueError):
        risk.exposure(local, DAY)


@pytest.mark.parametrize("gap", ["local", "empty_history", "failed_status"])
def test_incomplete_book_coverage_does_not_stop_verified_accounts(tmp_path, gap):
    def change(status, *_):
        status["books"]["A"]["positions"] = {"DEF": 1}
        if gap == "local":
            status["books"]["B"]["last_close"] = PRIOR
        elif gap == "empty_history":
            status["closes"] = []
    local, files = archive(tmp_path, cutoff=str(DAY), fault=change)
    if gap == "failed_status":
        manifest = files["status"].with_name("receipt.json")
        row = inputs.read(manifest)
        row["state"] = "partial"
        row["steps"]["status"] = {"state": "failed", "reason": "wrapper_failed"}
        store(manifest, row)
    symbols, strikes, issues = risk.exposure(local, DAY)
    assert "XLP" not in symbols and {"ABC", "TLT"} <= symbols and strikes["TLT"]
    assert ("DEF" in symbols) == (gap == "local")
    assert len(issues) == 1 and issues[0].startswith("Independent books excluded:")
