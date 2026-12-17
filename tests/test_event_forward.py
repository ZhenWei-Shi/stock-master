"""Offline tests for the registered 15:50 indicative study."""
from datetime import date, datetime, timedelta
import json
from types import SimpleNamespace

import pytest

from src import event_lab as lab
from src import event_forward as runner
from src import event_quotes as quotes
from src.event_quotes import ET, SOURCE, Unavailable
from src.gex_cboe import fetch_cboe_chain

KEY = "ABC_2026-12-17"
EV = dict(ticker="ABC", event_date="2026-12-17", timing="AMC", entry="2026-12-09",
          exit="2026-12-16", post="2026-12-18", registered="2026-12-01")
PAIR = dict(call="ABC261218C00100000", put="ABC261218P00100000", expiry=EV["post"], strike=100)


def at(day, hour=15, minute=50):
    return datetime(2026, 12, day, hour, minute, 25, tzinfo=ET)


def registry():
    return dict(calendar={"ABC": {"date": EV["event_date"], "timing": "AMC"}},
                calendar_checked={"ABC": at(8).isoformat()}, events={KEY: EV.copy()})


def raw(now):
    return {PAIR[k]: dict(latestQuote={"bp": 2, "ap": 2.1, "bs": 12, "as": 13, "t": now.isoformat()})
            for k in ("call", "put")}


class Fake:
    def __init__(self, now):
        self.now = now
        self.action = []

    def check_clock(self, day):
        assert self.now.date() == day

    def spot(self, symbol):
        return dict(price=101, time=self.now.isoformat())

    def select(self, symbol, spot, earliest):
        self.action.append("select")
        return PAIR

    def quote(self, contract, spot):
        self.action.append("quote")
        assert contract == PAIR
        return quotes.parse_pair(raw(self.now), contract, spot)


@pytest.fixture()
def archive(tmp_path, monkeypatch):
    path = tmp_path / "event_indicative.json"
    state = registry()

    def collect(day, client=None):
        ts = at(day)
        monkeypatch.setattr(runner, "clock", lambda: ts)
        state["calendar_checked"]["ABC"] = (ts - timedelta(days=1)).isoformat()
        return runner.collect(path, state, ts.date(), lambda: client or Fake(ts))

    return collect, state, path


def test_three_stages_exact_contract_repeat_and_no_fake_iv(archive):
    collect, state, path = archive
    old = dict(snapshots={"entry": {"source": "cboe"}}, results={"h1_ret": 99})
    state["events"][KEY].update(old)
    for day, calls in ((9, ["select", "quote"]), (16, ["select", "quote", "quote"]), (18, ["quote"])):
        api = Fake(at(day))
        report = collect(day, api)
        assert report["status"] == "captured" and report["source"] == SOURCE
        assert report == collect(day, api)
        assert api.action == calls
    results = runner.load_study(path)["events"][KEY]["results"]
    assert results["h1_ret"] == pytest.approx(4 / 4.2 - 1)
    assert results["realized_move"] == 0 and results["iv_crush"] is None
    assert results["h3_ret"] == pytest.approx(-0.05)
    assert state["events"][KEY]["results"]["h1_ret"] == 99


def test_exit_without_entry_can_still_register_h23(archive):
    collect, state, path = archive
    state["events"][KEY]["h1_contract"] = PAIR  # legacy contract must not be borrowed
    report = collect(16)
    assert report["status"] == "partial"
    assert report["issues"][KEY + ":exit"]["h1"] == "missing_same_source_entry"
    assert collect(18)["status"] == "captured"
    results = runner.load_study(path)["events"][KEY]["results"]
    assert results["h1_ret"] is None and results["h3_ret"] is not None


def test_no_prior_same_source_exit(archive):
    collect, state, path = archive
    state["events"][KEY]["h23_contract"] = PAIR
    assert collect(18)["issues"][KEY + ":post"] == "missing_same_source_exit"
    assert runner.load_study(path)["events"] == {}


def test_failed_source_is_not_a_success(archive):
    collect, _, path = archive
    api = Fake(at(9))
    api.quote = lambda *args: (_ for _ in ()).throw(Unavailable("HTTP_403"))
    result = collect(9, api)
    assert result["status"] == "blocked"
    assert result["issues"] == {KEY + ":entry": {"h1": "HTTP_403"}}
    assert runner.load_study(path)["events"] == {}


def test_redact_network_failures_and_no_substitution(archive):
    collect, _, path = archive
    api = Fake(at(9))
    api.check_clock = lambda *a: (_ for _ in ()).throw(OSError("sensitive_value"))
    assert collect(9, api)["issues"] == {"clock": "OSError"}
    assert "sensitive_value" not in path.read_text()


def test_wrong_date_rejected_and_moved_event_cancelled(archive):
    collect, state, path = archive
    assert collect(9)["status"] == "captured"
    state["calendar"]["ABC"]["timing"] = "BMO"
    assert collect(16)["status"] == "blocked"
    runner.reconcile(path, state)
    ev = runner.load_study(path)["events"][KEY]
    assert ev["cancelled"] and ev["results"] == {}


@pytest.mark.parametrize("k,v", [("timing", "unconfirmed"), ("event_date", "2026-12-18"),
                                 ("registered", "2026-12-09"), ("post", "2026-12-19")])
def test_registration_mismatch(archive, k, v):
    collect, state, _ = archive
    state["events"][KEY][k] = v
    assert collect(9)["status"] == "blocked"


@pytest.mark.parametrize("hour,minute", [(15, 49), (15, 55), (16, 0), (21, 0)])
def test_no_off_hours_capture(monkeypatch, tmp_path, hour, minute):
    ts = at(9, hour, minute)
    path = tmp_path / "empty.json"
    monkeypatch.setattr(runner, "clock", lambda: ts)
    with pytest.raises(Unavailable, match="outside_sampling_window"):
        runner.collect(path, registry(), ts.date())
    assert not path.exists()


def test_reject_source_mismatch_and_corruption(archive):
    collect, _, path = archive
    collect(9)
    raw_data = path.read_text()
    path.write_text(raw_data.replace(SOURCE, "opra"))
    with pytest.raises(ValueError):
        collect(16)
    path.write_text("broken")
    with pytest.raises(ValueError):
        collect(16)
    assert path.read_text() == "broken"


@pytest.mark.parametrize("field,bad", [("bs", 0), ("as", -1), ("bp", 3), ("ap", float("nan")),
                                       ("bp", float("inf")), ("bp", True), ("t", "2026-12-09T15:50:04")])
def test_bad_quotes_rejected(field, bad):
    ts = at(9)
    data = raw(ts)
    data[PAIR["call"]]["latestQuote"][field] = bad
    with pytest.raises(Unavailable):
        quotes.parse_pair(data, PAIR, Fake(ts).spot("ABC"))


def test_no_stale_future_or_misaligned_quotes():
    ts = at(9)
    for seconds in (121, -1, 61):
        with pytest.raises(Unavailable):
            quotes.validate_times([ts, ts - timedelta(seconds=seconds)], ts)
    assert quotes.stamp("2026-12-09T20:50:25.123456789Z") == ts.replace(microsecond=123456)
    assert quotes.stamp("2026-12-09T20:50:25.5Z") == ts.replace(microsecond=500000)


def test_contract_selection():
    def contract(side, root="ABC", strike=100):
        name = f"{root}261218{side[0].upper()}{strike * 1000:08d}"
        return dict(root_symbol=root, underlying_symbol=root, strike_price=str(strike), size="100",
                    tradable=True, status="active", symbol=name, type=side, expiration_date=EV["post"])

    rows = [contract("call"), contract("put"), contract("call", "ABB"), contract("put", "ABB"),
            contract("call", strike=105), contract("put", strike=105)]
    assert quotes.select_pair(rows, "ABC", 101, at(18).date()) == PAIR
    with pytest.raises(Unavailable):
        quotes.select_pair(rows, "ABC", 101, at(19).date())
    with pytest.raises(Unavailable):
        quotes.select_pair(rows + [rows[0]], "ABC", 101, at(18).date())


def test_market_http_no_redirects_and_no_cboe(monkeypatch):
    calls = []
    monkeypatch.setenv("ALPACA_API_KEY", "fixture")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "fixture")
    def deny(url, **options):
        calls.append((url, options))
        return SimpleNamespace(status_code=403)

    monkeypatch.setattr(quotes.requests, "get", deny)
    with pytest.raises(RuntimeError, match="disabled"):
        fetch_cboe_chain("ABC")
    with pytest.raises(Unavailable, match="HTTP_403"):
        quotes.Reader().quote(PAIR, {})
    assert len(calls) == 1 and not calls[0][1]["allow_redirects"]
    assert calls[0][1]["params"]["feed"] == "indicative"


def test_partial_refresh_reports_gap_and_preserves_confirmed_date(monkeypatch):
    state = registry()
    monkeypatch.setattr(lab, "next_earnings", lambda t: (_ for _ in ()).throw(TimeoutError()))
    assert lab.refresh_calendar(state, ["ABC"], force=True) == 0
    assert state["calendar_errors"] == {"ABC": "TimeoutError"}
    assert state["calendar"]["ABC"]["date"] == "2026-12-17"
    assert not state.get("calendar_updated")


def test_calendar_failure_after_capture_preserves_evidence(tmp_path, monkeypatch):
    registry_path = tmp_path / "event_lab.json"
    registry_path.write_text(json.dumps(registry()))
    monkeypatch.setattr(lab, "_FILE", str(registry_path))
    ts = at(9)
    monkeypatch.setattr(runner, "clock", lambda: ts)
    real = runner.collect
    monkeypatch.setattr(runner, "collect", lambda p, r, d: real(p, r, d, lambda: Fake(ts)))
    monkeypatch.setattr(lab, "default_universe", lambda _: [])
    monkeypatch.setattr(lab, "refresh_calendar", lambda *_: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(TimeoutError):
        lab.run_event_lab(today=ts.date())
    assert runner.load_study(tmp_path / "event_indicative.json")["days"][EV["entry"]]["status"] == "captured"
    assert json.loads(registry_path.read_text()) == registry()


def test_cannot_overwrite_bad_registry(tmp_path, monkeypatch):
    path = tmp_path / "event_lab.json"
    path.write_text("not json")
    monkeypatch.setattr(lab, "_FILE", str(path))
    with pytest.raises(ValueError):
        lab.run_event_lab()
    assert path.read_text() == "not json"


def test_summary_does_not_count_exit_only(archive):
    collect, state, path = archive
    collect(16)
    assert "0/0/0" in runner.summary(path)
    collect(18)
    assert "0/1/1" in runner.summary(path)
    state["events"][KEY]["cancelled"] = True
    runner.reconcile(path, state)
    assert "0/0/0" in runner.summary(path)


def test_closed_market_and_no_due(archive):
    collect, state, path = archive
    api = Fake(at(9))
    api.check_clock = lambda *_: (_ for _ in ()).throw(Unavailable("closed_or_wrong_clock"))
    assert collect(9, api)["status"] == "blocked"
    assert collect(11)["status"] == "no_due_events"
    assert not runner.load_study(path)["events"]


def test_diagnostic_never_claims_sample():
    result = quotes.diagnostics(Fake(at(9)), "ABC", at(18).date())
    assert result["recorded"] is False and result["source"] == SOURCE


def test_calendar_misses_are_retained_and_reported(monkeypatch):
    state = registry()
    future = datetime.now(ET).date() + timedelta(days=3)
    state["calendar"]["ABC"]["date"] = str(future)
    monkeypatch.setattr(lab, "next_earnings", lambda t: None)
    lab.refresh_calendar(state, ["ABC"], force=True)
    assert state["calendar"]["ABC"]["date"] == str(future)
    assert state["calendar_errors"] == {"ABC": "unconfirmed_refresh"}


def test_capture_and_registry_save_in_separate_files(archive, monkeypatch):
    # This synthetic registration predates the real feed launch.
    monkeypatch.setattr("src.event_coverage.SOURCE_START", at(9).date())
    _, state, path = archive
    registry_path = path.with_name("event_lab.json")
    registry_path.write_text(json.dumps(state))
    ts = at(9)
    monkeypatch.setattr(lab, "_FILE", str(registry_path))
    monkeypatch.setattr(runner, "clock", lambda: ts)
    real = runner.collect
    monkeypatch.setattr(runner, "collect", lambda p, r, d: real(p, r, d, lambda: Fake(ts)))
    monkeypatch.setattr(lab, "default_universe", lambda _: [])
    monkeypatch.setattr(lab, "refresh_calendar", lambda *_: 0)
    assert lab.run_event_lab(today=ts.date())["ok"]
    assert json.loads(registry_path.read_text()) == state
    assert runner.load_study(path)["events"][KEY]["snapshots"]["entry"]["source"] == SOURCE
