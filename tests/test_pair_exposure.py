from copy import deepcopy
from datetime import date, datetime, time, timedelta
import hashlib
import json
from types import SimpleNamespace

import pytest

from src.session_research import __main__ as night, risk
from src.session_research.market import ET
from src.session_research.pair_exposure import paired_puts


DAY = date(2026, 12, 9)
NEXT = DAY + timedelta(days=1)
CLOSE = time(16)
ARMS = {}
for name, sym, high, low in (("fixed_tlt", "TLT", 97, 95), ("scan", "ABC", 42, 40)):
    ARMS[name] = {"position": {"underlying": sym, "qty": 1, "expiry": "2027-01-15",
                               "short_sym": f"{sym}270115P{high*1000:08d}",
                               "long_sym": f"{sym}270115P{low*1000:08d}"}}


def independent(positions):
    return dict(mode="local_paper", initialized=True, rules_hash=risk.INDEPENDENT_RULES,
                closes=[{"session": str(DAY)}], books={
                    code: dict(code=code, last_close=str(DAY), positions=positions if code == "B" else {})
                    for code in risk.INDEPENDENT})


def put_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(tmp_path, style, slot="15:30", raw_gaps=None):
    local = tmp_path / ".local"
    out = local / "stock-audit/close-20261209/pair-status.json"
    stamp = f"{DAY}T{slot}:01-05:00"
    utc_hour = int(slot[:2]) + 5
    source = f".local/tlt-pair/forward/receipts/20261209T{utc_hour}{slot[3:]}010000000Z.json"
    digest = put_file(tmp_path / source, {"status": "partial" if raw_gaps else "recorded", "day": str(DAY),
                                         "slot": slot, "result": {"arms": ARMS, "gaps": raw_gaps or {}}})
    old = {"rule": "put-pair-v1", "report_day": str(DAY),
           "last": {"day": str(DAY), "slot": slot, "observed": stamp, "arms": deepcopy(ARMS), "gaps": {}}}
    compact = {"as_of": str(DAY), "read_only": True, "observations": 12, "last_et": stamp,
               "arms": deepcopy(ARMS), "sources": {source.replace("/", "\\"): digest},
               "prior": {arm: {"position": None} for arm in ARMS}}
    doc = {"legacy": old, "compact": compact, "both": {**old, **compact}}[style]
    put_file(out, doc)
    return local, out, doc


@pytest.mark.parametrize("style", ("legacy", "compact", "both"))
@pytest.mark.parametrize("slot,close", (("15:30", time(16)), ("13:05", time(13))))
def test_open_puts_and_regular_or_shortened_final_slot(tmp_path, style, slot, close):
    local, _, _ = archive(tmp_path, style, slot)
    assert paired_puts(local, DAY, close) == ({"fixed_tlt": ("TLT", 97), "scan": ("ABC", 42)}, [])


@pytest.mark.parametrize("failure", ["stale", "early", "missing", "broken_json", "malformed", "no_time",
                                     "no_zone", "no_proof", "source_changed", "not_read_only",
                                     "unknown", "future", "source_missing"])
def test_unverified_pair_is_partial_while_independent_symbols_are_monitored(tmp_path, monkeypatch, failure):
    local, path, doc = archive(tmp_path, "compact")
    if failure == "missing":
        path.unlink()
    elif failure == "broken_json":
        path.write_text("{", encoding="utf-8")
    else:
        if failure == "source_missing":
            (tmp_path / next(iter(doc["sources"])).replace("\\", "/")).unlink()
        if failure == "source_changed":
            doc["sources"][next(iter(doc["sources"]))] = "0" * 64
        doc = {"stale": {**doc, "as_of": "2026-12-08"}, "early": {**doc, "last_et": f"{DAY}T10:30:00-05:00"},
               "no_time": {**doc, "last_et": None}, "no_zone": {**doc, "last_et": f"{DAY}T15:30:00"},
               "not_read_only": {**doc, "read_only": False}, "malformed": [], "unknown": {"prior": ARMS},
               "no_proof": {**doc, "sources": {}}, "future": {**doc, "last_et": f"{NEXT}T15:30:00-05:00"}
               }.get(failure, doc)
        put_file(path, doc)
    monkeypatch.setattr(risk, "receipt", lambda *_: {})
    monkeypatch.setattr(risk, "account", lambda *_: {
        "alpaca": {"positions": []}, "files": {"claude_fund_book.json": {"data": {"shares": {}}},
        "etf_momentum_book.json": {"data": {"holdings": {}}}, "options_shadow.json": {"data": []}}})
    monkeypatch.setattr(risk, "source", lambda _, __, step, ___: {"positions": []} if step == "fries"
                        else independent({"XYZ": 1}))
    now = datetime.combine(DAY, time(21, 40), ET)
    row = {"t": str(DAY) + "T00:00:00-05:00", "o": 100, "h": 100, "l": 100, "c": 100, "v": 100}
    client = SimpleNamespace(daily=lambda syms, *_: {s: [row] for s in syms},
                             get=lambda _, syms, **kw: {"trades": {s: {"t": now.isoformat(), "p": 100}
                                                                    for s in syms}})
    data = risk.observe(local, now, {d: (time(9, 30), CLOSE) for d in (DAY, NEXT)}, client)
    assert data["status"] == "partial" and "paired shadow" in data["issues"][0]
    assert set(data["prices"]) == {"XYZ", "SPY", "SSO"}
    assert not data["missing"]


@pytest.mark.parametrize("invalid", [None, {}, {"qty": 0}, {"qty": True}, {"underlying": "TLT"},
                                     {"short_sym": "ABC270115C00050000"}, {"short_sym": "ABC270115P00000000"},
                                     {"long_sym": "ABC270115P00055000"}, {"expiry": "2026-12-08"},
                                     {"short_sym": "TLT270115P00050000"}])
def test_arm_conflict_or_malformed_position_preserves_other_arm(tmp_path, invalid):
    local, path, doc = archive(tmp_path, "compact")
    if invalid is None:
        doc["arms"]["scan"]["position"] = None  # authoritative source still shows an open spread
    elif not invalid:
        doc["arms"]["scan"] = {}  # absent is different from explicit null
    else:
        doc["arms"]["scan"]["position"].update(invalid)
    put_file(path, doc)
    positions, issues = paired_puts(local, DAY, CLOSE)
    assert positions == {"fixed_tlt": ("TLT", 97)}
    assert len(issues) == 1 and "scan" in issues[0]


def test_mixed_formats_disagree_on_one_arm_and_explicit_flat_is_supported(tmp_path):
    local, path, doc = archive(tmp_path, "both")
    doc["last"]["arms"]["fixed_tlt"]["position"] = None
    put_file(path, doc)
    positions, issues = paired_puts(local, DAY, CLOSE)
    assert positions == {"scan": ("ABC", 42)} and "disagree" in issues[0]
    local, path, doc = archive(tmp_path, "legacy")
    doc["last"]["arms"]["scan"]["position"] = None
    put_file(path, doc)
    assert paired_puts(local, DAY, CLOSE) == ({"fixed_tlt": ("TLT", 97)}, [])
    del doc["last"]["arms"]["scan"]
    put_file(path, doc)
    assert "scan" in paired_puts(local, DAY, CLOSE)[1][0]


def test_partial_source_is_not_reported_as_clear(tmp_path):
    local, _, _ = archive(tmp_path, "compact", raw_gaps={"scan": "missing exit quote"})
    positions, issues = paired_puts(local, DAY, CLOSE)
    assert set(positions) == {"scan", "fixed_tlt"} and "gaps" in issues[0]


def review_archive(tmp_path, day=DAY, slot="15:30", state="completed", arms=None, gaps=None, change=None):
    """Bind synthetic raw receipts, review and window, including hashes after field mutations."""
    from datetime import timezone

    local = tmp_path / ".local"
    folder = local / "stock-audit" / f"close-review-{day:%Y%m%d}"
    window = local / "stock-windows" / str(day) / "audit_close/receipt.json"
    nominal = datetime.combine(day, time(17, 15), ET)
    end = (nominal + timedelta(minutes=2)).astimezone(timezone.utc).isoformat()
    receipt = {"date_et": str(day), "phase": "audit_close", "state": state, "ended_utc": end}
    verification = {"phase": "audit_close", "decision": "consume_stock_window", "state": state,
                    "nominal": nominal.isoformat(), "native_end": end}
    rows = []
    for stamp in ("09:45", slot):
        observed = datetime.combine(day, time.fromisoformat(stamp), ET) + timedelta(seconds=2)
        name = observed.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S0000000Z.json")
        path = ".local/tlt-pair/forward/receipts/" + name
        row = {"path": path, "slot": stamp, "observed": observed.isoformat(), "gaps": {}}
        result = {"arms": {arm: {"position": None} for arm in ARMS}, "gaps": {}}
        raw = {"day": str(day), "slot": stamp, "status": "recorded", "result": result}
        if stamp == slot:
            result["arms"] = deepcopy(ARMS if arms is None else arms)
            if gaps:
                row["gaps"] = result["gaps"] = gaps
                raw["status"] = "partial"
            if change and change[0] == "raw":
                raw.update(change[1])
        row["sha256"] = put_file(tmp_path / path, raw)
        rows.append(row)
    check = {"day": str(day), "sqlite_read_only": True, "matching_payloads": len(rows), "rows": rows}
    if change and change[0] in ("row", "check", "receipt"):
        {"row": rows[-1], "check": check, "receipt": receipt}[change[0]].update(change[1])
    if change and change[0] == "duplicate":
        rows.insert(1, deepcopy(rows[0]))
        check["matching_payloads"] = len(rows)
    verification["paired"] = put_file(folder / "pair-check.json", check)
    verification["receipt_sha256"] = put_file(window, receipt)
    if change and change[0] == "verification":
        verification.update(change[1])
    put_file(folder / "verification.json", verification)
    return local


@pytest.mark.parametrize("day,slot,close,state", [
    (date(2026, 12, 30), "15:30", CLOSE, "completed"),
    (date(2026, 12, 29), "15:30", CLOSE, "partial"),
    (date(2026, 7, 8), "15:30", CLOSE, "completed"),
    (date(2026, 12, 24), "13:05", time(13), "completed"),
])
def test_review_uses_final_record_across_dst_and_short_sessions(tmp_path, day, slot, close, state):
    local = review_archive(tmp_path, day, slot, state)
    assert paired_puts(local, day, close) == ({"fixed_tlt": ("TLT", 97), "scan": ("ABC", 42)}, [])


@pytest.mark.parametrize("target,fields", [
    ("verification", {"phase": "audit_open"}),
    ("verification", {"decision": "skip"}),
    ("verification", {"state": "partial"}),
    ("verification", {"nominal": f"{NEXT}T17:15:00-05:00"}),
    ("verification", {"nominal": f"{DAY}T17:15:00"}),
    ("verification", {"nominal": f"{DAY}T09:15:00-05:00"}),
    ("verification", {"native_end": f"{DAY}T20:30:00+00:00"}),
    ("verification", {"paired": "0" * 64}),
    ("verification", {"receipt_sha256": "0" * 64}),
    ("receipt", {"date_et": str(NEXT)}),
    ("receipt", {"phase": "audit_open"}),
    ("receipt", {"ended_utc": f"{NEXT}T22:17:00+00:00"}),
    ("check", {"day": str(NEXT)}),
    ("check", {"sqlite_read_only": 1}),
    ("check", {"matching_payloads": 1}),
    ("check", {"rows": [], "matching_payloads": 0}),
    ("duplicate", {}),
    ("row", {"slot": "09:45"}),
    ("row", {"observed": f"{NEXT}T15:30:02-05:00"}),
    ("row", {"observed": f"{DAY}T15:35:00-05:00"}),
    ("row", {"observed": f"{DAY}T15:30:02"}),
    ("row", {"sha256": "0" * 64}),
    ("row", {"path": ".local/tlt-pair/forward/receipts/../receipts/20261209T2030020000000Z.json"}),
    ("raw", {"slot": "15:05"}),
    ("raw", {"day": str(NEXT)}),
    ("raw", {"status": "skipped"}),
    ("raw", {"result": {"gaps": {}}}),
])
def test_review_rejects_invalid_binding_and_ambiguous_rows(tmp_path, target, fields):
    local = review_archive(tmp_path, change=(target, fields))
    positions, issues = paired_puts(local, DAY, CLOSE)
    assert positions == {} and issues


@pytest.mark.parametrize("missing", [
    "stock-audit/close-review-20261209/verification.json",
    "stock-audit/close-review-20261209/pair-check.json",
    "stock-windows/2026-12-09/audit_close/receipt.json",
    "tlt-pair/forward/receipts/20261209T2030020000000Z.json",
])
def test_review_cannot_infer_flat_from_missing_evidence(tmp_path, missing):
    local = review_archive(tmp_path)
    (local / missing).unlink()
    positions, issues = paired_puts(local, DAY, CLOSE)
    assert positions == {} and issues


def test_review_rejects_other_session_close_even_with_consistent_hashes(tmp_path):
    local = review_archive(tmp_path, slot="13:05")
    positions, issues = paired_puts(local, DAY, CLOSE)
    assert positions == {} and issues


def test_review_partial_observation_keeps_known_exposures_and_warns(tmp_path):
    local = review_archive(tmp_path, gaps={"scan": "missing exit quote"}, state="partial")
    positions, issues = paired_puts(local, DAY, CLOSE)
    assert positions == {"fixed_tlt": ("TLT", 97), "scan": ("ABC", 42)} and issues


def test_review_explicit_flat_and_missing_position_are_distinct(tmp_path):
    arms = {arm: {"position": None} for arm in ARMS}
    local = review_archive(tmp_path, arms=arms)
    assert paired_puts(local, DAY, CLOSE) == ({}, [])
    arms["scan"] = {}
    arms["fixed_tlt"] = ARMS["fixed_tlt"]
    local = review_archive(tmp_path, arms=arms)
    positions, issues = paired_puts(local, DAY, CLOSE)
    assert positions == {"fixed_tlt": ("TLT", 97)} and "scan" in issues[0]


@pytest.mark.parametrize("style", ["legacy", "compact", "both"])
def test_review_and_existing_reports_agree_or_isolate_conflicting_arm(tmp_path, style):
    local, _, _ = archive(tmp_path, style)
    review_archive(tmp_path)
    assert paired_puts(local, DAY, CLOSE) == ({"fixed_tlt": ("TLT", 97), "scan": ("ABC", 42)}, [])
    arms = deepcopy(ARMS)
    arms["scan"]["position"]["qty"] = 2
    review_archive(tmp_path, arms=arms)
    positions, issues = paired_puts(local, DAY, CLOSE)
    assert positions == {"fixed_tlt": ("TLT", 97)} and "scan" in issues[0]


def test_unbound_old_review_summary_does_not_override_legacy_status(tmp_path):
    local, _, _ = archive(tmp_path, "legacy")
    folder = local / "stock-audit/close-review-20261209"
    put_file(folder / "verification.json", {"day": str(DAY)})
    put_file(folder / "pair-check.json", {"observations": 12})
    assert paired_puts(local, DAY, CLOSE) == ({"fixed_tlt": ("TLT", 97), "scan": ("ABC", 42)}, [])


@pytest.mark.parametrize("change", [("row", {"gaps": {"scan": "missing"}}), ("raw", {"status": "partial"})])
def test_review_and_raw_receipt_each_independently_signal_data_gaps(tmp_path, change):
    local = review_archive(tmp_path, change=change)
    positions, issues = paired_puts(local, DAY, CLOSE)
    assert positions == {"fixed_tlt": ("TLT", 97), "scan": ("ABC", 42)} and issues


def test_review_same_strike_monitors_both_arms_and_alerts_once_per_crossing(tmp_path, monkeypatch):
    arms = {arm: ARMS["fixed_tlt"] for arm in ARMS}
    local = review_archive(tmp_path, arms=arms)
    monkeypatch.setattr(risk, "account", lambda *_: {
        "alpaca": {"positions": []}, "files": {"claude_fund_book.json": {"data": {"shares": {}}},
        "etf_momentum_book.json": {"data": {"holdings": {}}}, "options_shadow.json": {"data": []}}})
    monkeypatch.setattr(risk, "source", lambda _, __, step, ___: {"positions": []} if step == "fries"
                        else independent({}))
    monkeypatch.setattr(night, "schedule", lambda *_: {d: (time(9, 30), CLOSE) for d in (DAY, NEXT)})
    bar = dict(t=f"{DAY}T00:00:00-05:00", o=98, h=98, l=98, c=98, v=10)
    now = datetime.combine(DAY, time(21, 45), ET)
    client = SimpleNamespace(daily=lambda syms, *_: {s: [bar] for s in syms})
    monkeypatch.setattr(night, "Market", lambda: client)
    for i, (price, expected) in enumerate(((97, ["TLT"]), (97, []), (98, []), (96.99, ["TLT"]))):
        stamp = now + timedelta(hours=i * 3)
        client.get = lambda _, syms, **kw: {"trades": {
            s: {"t": stamp.isoformat(), "p": price if s == "TLT" else 98} for s in syms}}
        result = night.run("night", local, stamp)
        assert result["monitored"] == 3 and not result["issues"]
        assert result["new_alerts"] == expected
        if expected:
            assert result["prices"]["TLT"]["short_put_at_or_below"] == ["pair-fixed_tlt", "pair-scan"]
