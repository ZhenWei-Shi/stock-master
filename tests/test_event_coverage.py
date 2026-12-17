"""No network, no broker calls and no production ledger paths."""
from copy import deepcopy
from datetime import date, datetime, time, timedelta
import json

import pytest

from src import event_forward as runner
from src import event_lab as lab
from src import event_quotes as quotes
from src.event_coverage import coverage, describe
from src.event_quotes import ET, SOURCE

ACTIVATION = date(2026, 12, 15)
D = date.fromisoformat
TS = time(15, 50, 10)


def at(d):
    return datetime.combine(d, TS, ET)


def example(symbol="ABC", release="2027-01-12", registered="2026-12-23", timing="BMO"):
    stages = {k: str(v) for k, v in lab.schedule_for(D(release), timing).items()}
    ev = dict(ticker=symbol, event_date=release, timing=timing, registered=registered, **stages)
    return dict(calendar={symbol: {"date": release, "timing": timing, "ts": release + "T08:00:00-05:00"}},
                calendar_checked={symbol: at(D(registered)).isoformat()},
                events={symbol + "_" + release: ev})


def empty():
    return dict(source=SOURCE, events={}, days={})


class Reader:
    def __init__(self, day):
        self.day = day

    def check_clock(self, day):
        assert day == self.day

    def spot(self, symbol):
        return dict(price=101, time=at(self.day).isoformat())

    def select(self, symbol, spot, earliest):
        pair = {"expiry": str(earliest), "strike": 100}
        for side in ("call", "put"):
            pair[side] = f"{symbol}{earliest:%y%m%d}{side[0].upper()}00100000"
        return pair

    def quote(self, contract, spot):
        latest = dict(bp=2, ap=2.1, bs=10, **{"as": 1}, t=at(self.day).isoformat())
        raw = {contract[k]: {"latestQuote": latest} for k in ("call", "put")}
        return quotes.parse_pair(raw, contract, spot)


@pytest.fixture()
def collect(tmp_path, monkeypatch):
    path = tmp_path / "event_indicative.json"

    def run(registry, day, factory=Reader):
        monkeypatch.setattr(runner, "clock", lambda: at(day))
        registry["calendar_checked"] = {s: at(day - timedelta(days=1)).isoformat()
                                        for s in registry["calendar"]}
        runner.collect(path, registry, day, lambda: factory(day))
        return runner.load_study(path)

    return run


def test_complete_same_feed_and_unduplicated_results(collect):
    reg = example()
    for d, stage, counts in [("2027-01-04", "entry_h1", (0, 0, 0)),
                             ("2027-01-11", "exit_h1", (1, 0, 0)),
                             ("2027-01-12", "post_h23", (1, 1, 1))]:
        day = D(d)
        ledger = collect(reg, day)
        report = coverage(reg, ledger, day)
        assert report["today"]["valid_stages"] == 1
        assert report["today"]["valid_pairs"][stage] == 1
        assert tuple(report["valid_results"].values()) == counts
        assert not any(report[k] for k in ("structural_gaps", "missed", "prior_blocked"))
        assert report == coverage(reg, collect(reg, day), day)
    assert not report["pending"]


def test_cutover_report_does_not_count_missing_legacy_entry(collect):
    reg = example("MU", "2026-12-17", "2026-12-01", "AMC")
    reg["events"]["MU_2026-12-17"]["snapshots"] = {"entry": {"source": "cboe"}}
    day = D("2026-12-16")
    ledger = collect(reg, day)
    original = deepcopy((reg, ledger))
    result = coverage(reg, ledger, day)
    assert result["today"]["raw_status"] == "partial"
    assert result["today"]["status"] == "captured_with_prior_gap"
    assert result["today"]["valid_pairs"] == {"entry_h1": 0, "exit_h1": 0, "exit_h23": 1, "post_h23": 0}
    assert result["structural_gaps"][0]["missing_date"] == "2026-12-09"
    assert result["pending"][0]["date"] == "2026-12-18"
    assert not result["missed"] and not result["alerts"]
    assert (reg, ledger) == original
    final = D("2026-12-18")
    assert coverage(reg, collect(reg, final), final)["valid_results"] == {"h1": 0, "h2": 1, "h3": 1}


def test_prelaunch_exit_blocks_post_without_retry(collect):
    reg = example("PRE", "2026-12-14", "2026-11-25", "AMC")
    result = coverage(reg, collect(reg, ACTIVATION), ACTIVATION)
    assert result["today"]["status"] == "prior_gap_only"
    assert result["structural_gaps"][0]["missing_date"] == "2026-12-11"
    assert not result["missed"]


def test_prelaunch_gap_does_not_hide_another_failure(collect):
    reg = example("PRE", "2026-12-14", "2026-11-25", "AMC")
    ledger = collect(reg, ACTIVATION)
    receipt = ledger["days"][str(ACTIVATION)]
    receipt["issues"] = {"PRE_2026-12-14:post": "calendar_stale"}
    assert coverage(reg, ledger, ACTIVATION)["today"]["status"] == "blocked"


def test_missing_entry_after_launch_is_never_relabelled_prelaunch(collect):
    reg = example()
    entry = D("2027-01-04")
    result = coverage(reg, empty(), entry)
    assert result["today"]["status"] == "no_receipt"
    assert "missing_observation" in {r["kind"] for r in result["alerts"]}
    exit_day = D("2027-01-11")
    ledger = collect(reg, exit_day)
    current = coverage(reg, ledger, exit_day)
    assert current["missed"][0]["date"] == str(entry)
    assert not current["structural_gaps"]
    assert current["prior_blocked"][0]["missing_date"] == str(entry)
    assert current["today"]["status"] == "partial"
    assert current["today"]["valid_pairs"]["exit_h23"] == 1
    assert current["today"]["valid_pairs"]["exit_h1"] == 0


def test_receipt_without_due_distinct_from_missing_receipt(collect):
    reg = example()
    day = D("2026-12-28")
    assert coverage(reg, empty(), day)["today"]["status"] == "no_receipt"
    assert coverage(reg, collect(reg, day), day)["today"]["status"] == "no_due_events"


def test_calendar_watch_registration_warning_and_deadline(collect):
    reg = example()
    reg["events"].clear()
    day = D("2026-12-16")
    preview = coverage(reg, collect(reg, day), day)
    row = preview["next_entries"][0]
    assert row == dict(key="ABC_2027-01-12", opens="2026-12-23", deadline="2026-12-31",
                       entry="2027-01-04", exit="2027-01-11", status="watch")
    assert "未到登记期" in describe(preview)
    day = D(row["opens"])
    result = coverage(reg, collect(reg, day), day)
    assert result["alerts"][0]["kind"] == "unregistered"
    day = D(row["deadline"])
    result = coverage(reg, collect(reg, day), day)
    assert {"unregistered", "entry_soon"} <= {x["kind"] for x in result["alerts"]}
    valid = example()
    result = coverage(valid, collect(valid, day), day)
    assert result["next_entries"][0]["status"] == "registered"
    assert {x["kind"] for x in result["alerts"]} == {"entry_soon"}


def test_post_window_registration_flags_late_entry(collect):
    reg = example(registered="2027-01-04")
    day = D("2027-01-04")
    source = deepcopy(reg)
    source["events"].clear()
    report = coverage(reg, collect(source, day), day)
    assert report["today"]["status"] == "blocked"
    assert report["missed"][0]["reason"] == "late_registration"


def test_scheduled_flow_registers_before_entry_and_publishes_coverage(tmp_path, monkeypatch):
    state = example()
    state["events"].clear()
    path = tmp_path / "event_lab.json"
    path.write_text(json.dumps(state))
    monkeypatch.setattr(lab, "_FILE", str(path))
    monkeypatch.setattr(lab, "default_universe", lambda _: ["ABC"])
    monkeypatch.setattr(lab, "refresh_calendar", lambda *_: 0)
    collect = runner.collect
    monkeypatch.setattr(runner, "collect", lambda p, r, d: collect(p, r, d, lambda: Reader(d)))
    for day in ("2026-12-23", "2026-12-31", "2027-01-04", "2027-01-11", "2027-01-12"):
        d = D(day)
        monkeypatch.setattr(runner, "clock", lambda: at(d))
        state = json.loads(path.read_text())
        state["calendar_checked"]["ABC"] = at(d - timedelta(days=1)).isoformat()
        path.write_text(json.dumps(state))
        result = lab.run_event_lab(today=d)
        assert result["ok"]
        assert result["registered"] == (["ABC_2027-01-12"] if day == "2026-12-23" else [])
        ledger = runner.load_study(path.with_name("event_indicative.json"))
        assert ledger["coverage"] == result["coverage"]
        if day == "2026-12-31":
            assert result["coverage"]["alerts"][0]["kind"] == "entry_soon"
    assert ledger["coverage"]["valid_results"] == {"h1": 1, "h2": 1, "h3": 1}
    assert ledger["events"]["ABC_2027-01-12"]["registered"] == "2026-12-23"


def test_horizon_incomplete_or_refresh_timeout_warns(collect):
    reg = example()
    reg["calendar_universe"] = ["ABC", "DEF"]
    reg["calendar_errors"] = {"DEF": "refresh_budget"}
    day = D("2026-12-30")
    result = coverage(reg, collect(reg, day), day)
    kinds = {item["kind"] for item in result["alerts"]}
    assert {"incomplete_calendar", "calendar_refresh_failed", "calendar_check_required"} <= kinds


def test_incomplete_batch_is_not_marked_as_fully_refreshed(monkeypatch):
    state = dict(calendar={}, events={})
    calls = []

    def lookup(symbol):
        calls.append(symbol)
        if symbol == "DEF":
            raise TimeoutError
        return None

    monkeypatch.setattr(lab, "next_earnings", lookup)
    assert lab.refresh_calendar(state, ["ABC", "DEF"]) == 1
    assert state["calendar_errors"] == {"DEF": "TimeoutError"}
    assert not state.get("calendar_updated")
    assert calls == ["ABC", "DEF"]
    state["calendar_updated"] = datetime.now(ET).isoformat()
    state["calendar_errors"].clear()
    lab.refresh_calendar(state, ["ABC", "DEF"])
    assert calls[-2:] == ["DEF", "DEF"]


@pytest.mark.parametrize("bad", ["source", "stage", "invalid_at", "missing", "wrong_pair",
                                 "backdated", "results", "mixed", "unregistered"])
def test_never_combine_unverified_samples(collect, bad):
    reg = example()
    collect(reg, D("2027-01-04"))
    day = D("2027-01-11")
    ledger = collect(reg, day)
    ev = next(iter(ledger["events"].values()))
    if bad == "source":
        ledger["days"][str(day)]["source"] = "Cboe"
    if bad == "stage":
        ev["snapshots"]["exit"]["source"] = "Cboe"
    if bad == "invalid_at":
        ev["snapshots"]["entry"]["at"] = at(day).isoformat()
    if bad == "missing":
        ledger["days"].pop("2027-01-04")
    if bad == "wrong_pair":
        ev["snapshots"]["exit"]["h1"]["contract"]["strike"] = 200
    if bad == "backdated":
        ev["registered"] = "2027-01-11"
    if bad == "results":
        ev["results"]["h3_ret"] = 0.50
    if bad == "mixed":
        ev["snapshots"]["exit"]["h23"]["source"] = "OPRA"
    if bad == "unregistered":
        reg["events"].clear()
    with pytest.raises(ValueError):
        coverage(reg, ledger, day)


def test_cli_and_bot_use_same_registry_and_valid_counts(collect, tmp_path, monkeypatch):
    from src import telegram_bot, options_watch, overnight_lab
    reg = example("MU", "2026-12-17", "2026-12-01", "AMC")
    day = D("2026-12-16")
    collect(reg, day)
    path = tmp_path / "event_lab.json"
    path.write_text(json.dumps(reg))
    monkeypatch.setattr(lab, "_FILE", str(path))
    rendered = lab.summarize()
    assert "启用前缺口 1" in rendered and "启用后漏采 0" in rendered
    assert "H1/H2/H3 完整结果 0/0/0" in rendered
    assert "2026-12-18 MU" in rendered
    sent = []
    monkeypatch.setattr(telegram_bot, "send", sent.append)
    monkeypatch.setattr(overnight_lab, "summarize", lambda: "H4")
    monkeypatch.setattr(options_watch, "status_line", lambda: "options")
    telegram_bot.handle_command("/events")
    assert sent == [rendered + "\nH4\noptions"]
