"""Synthetic receipts only. Use the normal lock, publication and summary code."""
from datetime import datetime, timedelta
import json
from pathlib import Path

import pytest

from src.session_research import __main__ as job
from src.session_research.market import ET
from src.session_research.risk import _alerts


START = datetime(2026, 12, 29, 21, 45, tzinfo=ET)
PAIR = {"pair-fixed_tlt": 99, "pair-scan": 99}


def tick(price=99, strikes=PAIR):
    return _alerts({"price": price}, 100, strikes)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "schedule", lambda *_: {})
    monkeypatch.setattr(job, "Market", lambda: None)

    def sample(hour, prices, missing=(), issues=(), **extra):
        now = START + timedelta(hours=hour)
        day = (now + timedelta(hours=3)).date()
        alerts = [s for s, t in prices.items() if t["move_alert"] or t["short_put_at_or_below"]]
        receipt = dict(status="partial" if missing or issues else "checked",
                       observed_at=now.isoformat(), trade_date=str(day), prices=prices,
                       missing={s: ["no fresh trade"] for s in missing}, unobserved=list(missing),
                       issues=list(issues), alerts=alerts, **extra)
        monkeypatch.setattr(job, "observe", lambda *_: receipt)
        return job.run("night", tmp_path, now)
    return sample


def test_gaps_do_not_reset_either_signal_or_merge_across_trade_dates(run):
    first = run(0, {"TLT": tick(97)})
    assert first["new_alerts"] == ["TLT"]
    assert first["prices"]["TLT"]["short_put_at_or_below"] == list(PAIR)
    gap = run(3, {}, ["TLT"], ["no tape"])
    assert gap["new_missing"] == gap["new_unobserved"] == ["TLT"]
    repeat = run(6, {}, ["TLT"], ["no tape"])
    assert not repeat["new_missing"] and not repeat["new_unobserved"] and not repeat["new_issues"]
    same = run(9, {"TLT": tick(97)})
    assert same["alerts"] == same["recovered_ongoing_alerts"] == ["TLT"]
    assert not same["new_alerts"] and not same["prices"]
    saved = json.loads(Path(same["path"]).read_bytes())
    assert saved["prices"]["TLT"]["strikes"] == PAIR
    assert not run(11, {"TLT": tick(97)})["recovered_ongoing_alerts"]
    assert run(24, {"TLT": tick(97)})["new_alerts"] == ["TLT"]


def test_temporary_loss_of_one_or_both_arms_and_confirmed_reentry(run):
    assert run(0, {"TLT": tick()})["new_alerts"] == ["TLT"]
    # An unverified arm cannot be cleared by the other arm's clean observation.
    partial = run(3, {"TLT": tick(100, {"pair-scan": 99})}, issues=["paired shadow incomplete"])
    assert not partial["new_alerts"]
    fixed = run(6, {"TLT": tick(99, {"pair-fixed_tlt": 99})})
    assert not fixed["new_alerts"] and fixed["recovered_ongoing_alerts"] == ["TLT"]
    assert run(7, {"TLT": tick()})["new_alerts"] == ["TLT"]  # scan crossed again
    assert not run(8, {"TLT": tick(100, {})}, paired_exposure={"verified": False})["alerts"]
    both = run(9, {"TLT": tick()}, paired_exposure={"verified": True})
    assert not both["new_alerts"] and both["recovered_ongoing_alerts"] == ["TLT"]
    assert not run(10, {"TLT": tick(100)})["alerts"]
    assert run(11, {"TLT": tick()})["new_alerts"] == ["TLT"]


def test_new_labels_and_direction_changes_are_independent_per_symbol(run):
    assert run(0, {"TLT": tick(), "XYZ": tick(103, {})})["new_alerts"] == ["TLT", "XYZ"]
    run(3, {}, ["TLT", "XYZ"])
    more = {"paper-1": 99, **PAIR}
    changed = run(6, {"TLT": tick(97, more), "XYZ": tick(97, {})})
    assert changed["new_alerts"] == ["TLT", "XYZ"]  # simultaneous causes still produce one alert
    reordered = dict(reversed(list(more.items())))
    assert not run(7, {"TLT": tick(99, reordered), "XYZ": tick(97, {})})["new_alerts"]
    assert run(8, {"TLT": tick(99, {**more, "paper-2": 99})})["new_alerts"] == ["TLT"]
    assert run(9, {"TLT": tick(97, more)})["new_alerts"] == ["TLT"]  # move returned after clear
    assert not run(10, {"TLT": tick(97, {})})["new_alerts"]
    assert run(11, {"TLT": tick(103, {})})["new_alerts"] == ["TLT"]


@pytest.mark.parametrize("damage", ["syntax", "wrong_day", "wrong_time", "bad_tick", "string_tick", "no_price", "invalid_strike"])
def test_damaged_history_is_visible_and_cannot_clear_an_earlier_alert(run, damage):
    run(0, {"TLT": tick()})
    path = Path(run(3, {"TLT": tick(100)})["path"])
    doc = json.loads(path.read_bytes())
    if damage == "wrong_day":
        doc["trade_date"] = "2026-12-29"
    elif damage == "wrong_time":
        doc["observed_at"] = START.isoformat()
    elif damage == "bad_tick":
        doc["prices"]["XYZ"] = {}
    elif damage == "string_tick":
        doc["prices"]["XYZ"] = "malformed"
    elif damage == "no_price":
        doc["prices"]["TLT"]["price"] = None
    elif damage == "invalid_strike":
        doc["prices"]["TLT"]["strikes"]["pair-scan"] = None
    raw = b"{" if damage == "syntax" else json.dumps(doc).encode()
    path.write_bytes(raw)
    later = run(6, {"TLT": tick()})
    assert later["status"] == "partial" and "alert history" in later["new_issues"][0]
    assert not later["new_alerts"]
    assert not run(9, {"TLT": tick()})["new_issues"]
    assert path.read_bytes() == raw


def test_same_second_never_overwrites_existing_evidence(run):
    first = Path(run(0, {"TLT": tick()})["path"])
    frozen = first.read_bytes()
    with pytest.raises(FileExistsError):
        run(0, {"TLT": tick(100)})
    assert first.read_bytes() == frozen
    assert not run(3, {"TLT": tick()})["new_alerts"]
