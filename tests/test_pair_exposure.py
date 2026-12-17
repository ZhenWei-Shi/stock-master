from copy import deepcopy
from datetime import date, datetime, time, timedelta
import hashlib
import json
from types import SimpleNamespace

import pytest

from src.session_research import risk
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
                        else {"closes": [{"session": str(DAY)}], "books": {"b": {"positions": {"XYZ": 1}}}})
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
