from datetime import date, time
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from src import kline_crosscheck as check
from src.session_research import recovery

DAY = pd.Timestamp("2026-12-14")
SIP = dict(open=636.50, high=636.50, low=622.35, close=626.12, volume=983467)


def frame():
    return pd.DataFrame([dict(symbol="DE", date=DAY, open=636.5, high=633.8, low=622.35,
                              close=626.12, adj_close=626.12, volume=982056., split=0., dividend=0.)])


def review(tmp_path, session=DAY):
    access = tmp_path / "access.json"
    access.write_text("{}")
    return check.CrossCheck(session, set(), access, Mock(return_value=SIP))


def test_review_range_before_validation_and_reuse_on_next_session(tmp_path):
    review_bar = review(tmp_path, DAY + pd.Timedelta(days=1))
    data = frame()
    data.loc[0, "adj_close"] = 612.10
    proof = review_bar.review("DE", data)["sip_cross_checks"][0]
    assert proof["yahoo"]["high"] == 633.8 and proof["sip_raw_daily"] == SIP
    assert data.iloc[0].high == 636.5 and data.iloc[0].volume == SIP["volume"]
    assert data.iloc[0].adj_close == 612.10
    assert review_bar.review("DE", data) is None
    assert review_bar.reader.call_count == 1


@pytest.mark.parametrize("field,value", [("split", 2.), ("dividend", 1.), ("open", 636.57),
                                         ("low", 623.), ("close", 625.), ("volume", 23.),
                                         ("adj_close", 610.), ("volume", 983467.5)])
def test_conflict_never_replaces_bad_row(tmp_path, field, value):
    data = frame()
    data.loc[0, field] = value
    before = data.copy()
    with pytest.raises(ValueError):
        review(tmp_path).review("DE", data)
    pd.testing.assert_frame_equal(data, before)


def test_future_split_and_bad_history_block(tmp_path):
    checker = review(tmp_path, DAY + pd.Timedelta(days=1))
    data = frame()
    data.loc[1] = data.iloc[0].copy()
    data.loc[1, "date"] += pd.Timedelta(days=1)
    data.loc[1, "split"] = 2.
    with pytest.raises(ValueError):
        checker.review("DE", data)
    data.loc[1, "split"] = 0.
    data.loc[0, "close"] = float("nan")
    with pytest.raises(ValueError):
        checker.review("DE", data)
    checker.reader.assert_not_called()


def test_disabled_and_limited(tmp_path):
    assert check.CrossCheck(DAY, set(), tmp_path/"missing").review("DE", frame()) is None
    checker = review(tmp_path)
    for _ in range(3):
        checker.review("DE", frame())
    with pytest.raises(ValueError, match="budget"):
        checker.review("DE", frame())
    assert checker.reader.call_count == 3


def test_partial_close_requires_verified_reference_and_official_time(tmp_path, monkeypatch):
    data = frame()
    data.loc[0, ["close","adj_close"]] = float("nan")
    monkeypatch.setattr(check, "datetime", SimpleNamespace(now=lambda tz: DAY.tz_localize(tz)))
    monkeypatch.setattr(recovery, "regular_close", lambda *args: (626.12, "2026-12-14T16:00:02-05:00"))
    checker = review(tmp_path)
    checker.early_closes = {DAY.date()}
    proof = checker.review("DE", data)["sip_cross_checks"][0]
    assert data.close.iloc[0] == data.adj_close.iloc[0] == 626.12
    assert proof["yahoo"]["close"] is None and proof["regular_time"]
    assert checker.reader.call_args.args[-1] == time(13)
    bad = frame()
    bad.loc[0, ["close", "adj_close"]] = float("nan")
    monkeypatch.setattr(recovery, "regular_close", lambda *args: (620., "t"))
    with pytest.raises(ValueError, match="disagreement"):
        checker.review("DE", bad)


def test_secondary_cannot_bypass_yahoo_overlap_and_action_guard(tmp_path, monkeypatch):
    checker = review(tmp_path)
    hist = pd.DataFrame([dict(Open=636.5, High=633.8, Low=622., Close=None, Volume=100,
                              Dividends=0., **{"Stock Splits":0.})],
                        index=[DAY.tz_localize("America/New_York")])
    evidence = {}
    monkeypatch.setattr(check, "prepare_close", Mock(side_effect=check.IncompleteClose("test", evidence)))
    with pytest.raises(check.IncompleteClose):
        checker.prepare("DE", hist, {})
    evidence["overlap_verified"] = True
    assert checker.prepare("DE", hist, {})[1]["requires_second_source"]
    evidence["replacement_bar"] = {"Dividends": 1.}
    with pytest.raises(check.IncompleteClose):
        checker.prepare("DE", hist, {})


def test_reader_limits_subprocess_and_response(tmp_path):
    config = tmp_path/"sip.json"
    shell = tmp_path/"registered shell"/"pwsh.exe"
    shell.parent.mkdir()
    shell.touch()
    config.write_text(json.dumps({"credential_file": str(config), "powershell": str(shell)}))
    tr = dict(t="2026-12-14T05:00:00Z", o=636.5, h=636.5, l=622.35, c=626.12, v=983467)
    response = {"bars": {"DE": [tr]}}
    call = lambda: check.read_sip(config, "DE", date(2026,12,14), time(16))
    with patch.object(check.subprocess, "run") as worker:
        worker.return_value = SimpleNamespace(stdout=json.dumps(response), returncode=0)
        assert call() == SIP
        assert worker.call_args.args[0][0] == str(shell)
        assert worker.call_args.kwargs["timeout"] == 22
        response["next_page_token"] = "more"
        worker.return_value.stdout = json.dumps(response)
        with pytest.raises(ValueError):
            call()
        worker.return_value = SimpleNamespace(stderr="secret", returncode=1)
        with pytest.raises(ValueError) as error:
            call()
        assert "secret" not in str(error.value)


@pytest.mark.parametrize("bad", [None, 1, "", "pwsh.exe", "bin/pwsh.exe", "missing", "wrong", "dir"])
def test_never_fall_back_to_path(tmp_path, bad):
    config = tmp_path/"sip.json"
    if bad in ("wrong", "missing", "dir"):
        path = tmp_path/("other.exe" if bad == "wrong" else "pwsh.exe")
        if bad == "wrong":
            path.touch()
        if bad == "dir":
            path.mkdir()
        bad = str(path)
    values = {"credential_file": str(config)}
    if bad is not None:
        values["powershell"] = bad
    config.write_text(json.dumps(values))
    with patch.object(check.subprocess, "run") as worker, pytest.raises(ValueError, match="PowerShell"):
        check.read_sip(config, "DE", DAY.date(), time(16))
    worker.assert_not_called()


@pytest.mark.parametrize("fault", [FileNotFoundError("private"), check.subprocess.TimeoutExpired("private", 22)])
def test_launch_fault_has_bar_context_without_private_parameters(tmp_path, fault):
    config = tmp_path/"sip.json"
    shell = tmp_path/"pwsh.exe"
    shell.touch()
    config.write_text(json.dumps({"credential_file": str(config), "powershell": str(shell)}))
    data = frame()
    original = data.copy()
    with patch.object(check.subprocess, "run", side_effect=fault), pytest.raises(ValueError) as caught:
        check.CrossCheck(DAY, set(), config).review("DE", data)
    assert type(fault).__name__ in str(caught.value)
    assert "private" not in str(caught.value)
    assert caught.value.observations == dict(stage="sip_read", bar_date="2026-12-14",
                                             missing_close=False, bad_high=True, bad_low=False)
    pd.testing.assert_frame_equal(data, original)


def test_verification_failure_is_distinct_from_reader_failure(tmp_path):
    checker = review(tmp_path)
    checker.reader.return_value = dict(SIP, close=625.)
    with pytest.raises(ValueError, match="source disagreement") as caught:
        checker.review("DE", frame())
    assert caught.value.observations["stage"] == "sip_verify"
