"""No live data. Exercise the production lock, immutable claim and full exposure validator."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta, time
import json
from pathlib import Path
import sys

import pytest

from src.session_research import __main__ as job, risk
from src.session_research.night_slot import window
from tests.test_stale_exposure import archive, DAY, NOW


def sample(now=NOW):
    return dict(trade_date=str(DAY + timedelta(days=1)), observed_at=now.isoformat(),
                status="checked", prices={}, issues=[], alerts=[], missing={})


@pytest.fixture
def scheduled(monkeypatch,tmp_path):
    local, _ = archive(tmp_path)
    monkeypatch.setattr(job, "Market", lambda: None)
    calls = []
    def fake(_, now, calendar, market):
        calls.append(now)
        return sample(now)
    monkeypatch.setattr(job, "observe", fake)
    return local, calls


def test_parallel_and_restarted_runs_do_not_consume_a_second_observation(scheduled):
    local, calls = scheduled
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: job.run("night", local, NOW), range(2)))
    assert sorted(r["status"] for r in results) == ["already_recorded", "checked"]
    assert job.run("night", local, NOW + timedelta(seconds=3))["status"] == "already_recorded"
    assert len(calls) == 1 and len(list(local.glob("extended-session-watch/risk/*/*.json"))) == 1
    assert job.run("night", local, NOW + timedelta(hours=3))["status"] == "checked"
    assert len(calls) == 2


def test_changed_output_and_orphaned_claim_stop(scheduled, monkeypatch):
    local,calls = scheduled
    first = job.run("night", local, NOW)
    Path(first["path"]).write_bytes(b"{}")
    assert job.run("night", local, NOW)["status"] == "uncertain"
    assert len(calls) == 1
    def crash(*_):
        raise RuntimeError("test interruption")
    monkeypatch.setattr(job, "observe", crash)
    later = NOW + timedelta(hours=3)
    with pytest.raises(RuntimeError):
        job.run("night",local,later)
    assert job.run("night",local,later)["status"] == "uncertain"


def test_preexisting_archives_and_expired_lock_wait(scheduled):
    local, calls = scheduled
    assert job.run("night",local,NOW,clock=lambda: NOW+timedelta(minutes=30))["status"]=="outside_window"
    old = local / "extended-session-watch/risk" / sample()["trade_date"] / (NOW.strftime("%Y%m%dT%H%M%S%z")+".json")
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps(sample()))
    assert job.run("night",local,NOW+timedelta(minutes=21))["status"]=="already_recorded"
    assert not calls


@pytest.mark.parametrize("minute,valid", [(-1,False),(0,True),(15,True),(29,True),(30,False)])
def test_exact_window(minute,valid):
    assert (window(NOW+timedelta(minutes=minute)) == NOW) == valid


@pytest.mark.parametrize("p,ref,expected", [(76.93,78.5,True),(67.32,66,True),(76.931,78.5,False),
    (67.319,66,False),(76.929,78.5,True),(67.321,66,True)])
def test_decimal_boundary(p,ref,expected):
    assert risk._alerts({"price":p},ref,{})["move_alert"] is expected


def test_full_cli_uses_no_market_or_scheduler(tmp_path,monkeypatch,capsys):
    local, paths=archive(tmp_path,cutoff=str(DAY))
    monkeypatch.setattr(sys,"argv",["x","exposure-check","--day",str(DAY),"--close","16:00","--local",str(local)])
    monkeypatch.setattr(job,"Market",lambda: pytest.fail("unexpected market request"))
    assert job.main()==0
    assert json.loads(capsys.readouterr().out)["independent"]=="verified"
    paths["status"].write_bytes(b"{}")
    assert job.main()==2
    assert json.loads(capsys.readouterr().out)["issues"]==["invalid_exposure"]


def test_partial_books_are_explicit(tmp_path):
    local,_=archive(tmp_path)
    result=risk.exposure_summary(local,DAY,time(16))
    assert result["status"]==result["independent"]=="partial"
    assert result["issues"]==["independent_gap"] and result["monitored"]==7
