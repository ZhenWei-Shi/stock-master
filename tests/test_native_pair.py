"""The native paired publication must agree with the frozen observations."""
from copy import deepcopy
from datetime import date, datetime, time, timedelta, timezone
import json

import pytest

from src.session_research.market import ET
from src.session_research.pair_exposure import readback
from .test_pair_exposure import ARMS, CLOSE, DAY, archive, put_file


SLOTS = ("09:45", "10:30", "11:05", "11:35", "12:05", "12:35", "13:05",
         "13:35", "14:10", "14:35", "15:05", "15:30")
EXPECTED = {"fixed_tlt": ("TLT", 97), "scan": ("ABC", 42)}


def publish(tmp_path, day=DAY, close=CLOSE, missing=(), partial=(), flat=False, edit=None):
    local = tmp_path / ".local"
    report = local / "stock-audit" / day.strftime("close-%Y%m%d") / "pair-status.json"
    manifest = local / "stock-windows" / str(day) / "audit_close/receipt.json"
    slots = SLOTS[:7] if close == time(13) else SLOTS
    arms = deepcopy(ARMS)
    for book in arms.values():
        book["cash_cents"] = 200000
        if flat:
            book["position"] = None
    verified = [slot for slot in slots if slot not in missing]
    sources = {}
    for slot in verified:
        stamp = datetime.combine(day, time.fromisoformat(slot), ET) + timedelta(seconds=2)
        name = stamp.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S0000000Z.json")
        path = ".local/tlt-pair/forward/receipts/" + name
        gaps = {"scan": "unavailable quote"} if slot in partial else {}
        raw = dict(day=str(day), slot=slot, status="partial" if gaps else "recorded",
                   result=dict(arms=deepcopy(arms), gaps=gaps))
        if edit and edit[0] == "raw" and slot == slots[-1]:
            edit[1](raw)
        sources[path] = put_file(tmp_path / path, raw)
    doc = dict(schema="paired-close-v1", day=str(day), close=close.strftime("%H:%M"), slot=slots[-1],
               observed=stamp.isoformat(), arms=arms, gaps=gaps, sources=sources, ledger_sha256="a" * 64,
               verified_slots=verified, missing_slots=list(missing), partial_slots=list(partial))
    if edit and edit[0] == "doc":
        edit[1](doc)
    entry = dict(schema="paired-close-v1", state="partial" if partial or missing else "ok",
                 path=report.relative_to(tmp_path).as_posix(), sha256=put_file(report, doc),
                 close=doc["close"], slot=doc["slot"], observed=doc["observed"],
                 verified=len(doc["verified_slots"]), partial_slots=doc["partial_slots"],
                 missing_slots=doc["missing_slots"])
    if edit and edit[0] == "entry":
        entry.update(edit[1])
    end = datetime.combine(day, time(17, 17), ET).astimezone(timezone.utc)
    receipt = dict(date_et=str(day), phase="audit_close", state="partial" if missing or partial else "completed",
                   ended_utc=end.isoformat(), paired=entry)
    if edit and edit[0] == "receipt":
        receipt.update(edit[1])
    put_file(manifest, receipt)
    return local, report, manifest, [tmp_path / path for path in sources]


@pytest.mark.parametrize("day,close", [
    (DAY, CLOSE), (date(2026, 7, 8), CLOSE), (date(2026, 12, 24), time(13)),
])
def test_native_close_calendar_and_two_arms(tmp_path, day, close):
    local, _, _, sources = publish(tmp_path, day, close)
    assert len(sources) == (7 if close == time(13) else 12)
    assert readback(local, day, close) == dict(day=str(day), close=close.strftime("%H:%M"),
                                               arms=EXPECTED, status="verified", issues=[])
    mismatch = readback(local, day, time(13) if close == CLOSE else CLOSE)
    assert mismatch["status"] == "unavailable" and not mismatch["arms"]


def test_unrelated_partial_audit_can_have_two_verified_flat_arms(tmp_path):
    local, *_ = publish(tmp_path, flat=True, edit=("receipt", {"state": "partial"}))
    result = readback(local, DAY, CLOSE)
    assert result["status"] == "verified" and not result["arms"] and not result["issues"]
    with pytest.raises(ValueError):
        readback(local, DAY, time(14))


@pytest.mark.parametrize("missing,partial,terms", [
    (("09:45",), (), ["intraday"]), ((), ("10:30",), ["intraday"]),
    ((), ("15:30",), ["final"]), (("10:30",), ("15:30",), ["final", "intraday"]),
])
def test_partial_preserves_positions_and_names_real_gaps(tmp_path, missing, partial, terms):
    local, *_ = publish(tmp_path, missing=missing, partial=partial)
    result = readback(local, DAY, CLOSE)
    assert result["status"] == "partial" and result["arms"] == EXPECTED
    assert all(term in " ".join(result["issues"]) for term in terms)


@pytest.mark.parametrize("target,field,value", [
    ("receipt", "phase", "audit_open"), ("receipt", "state", "holiday_skip"),
    ("receipt", "date_et", "2026-12-10"), ("receipt", "ended_utc", "2026-12-10T22:17:00Z"),
    ("entry", "schema", "wrong"), ("entry", "state", "failed"), ("entry", "state", "partial"),
    ("entry", "path", ".local/stock-audit/close-review-20261209/pair-status.json"),
    ("entry", "sha256", "f" * 64), ("entry", "observed", f"{DAY}T15:30:04-05:00"),
    ("entry", "verified", 11), ("entry", "close", "13:00"), ("entry", "slot", "13:05"),
    ("entry", "missing_slots", ["09:45"]), ("entry", "partial_slots", ["10:30"]),
])
def test_native_window_must_bind_report_and_summary(tmp_path, target, field, value):
    local, *_ = publish(tmp_path, edit=(target, {field: value}))
    result = readback(local, DAY, CLOSE)
    assert result["status"] == "unavailable" and result["issues"] and not result["arms"]


@pytest.mark.parametrize("edit", [
    ("doc", lambda d: d.update(ledger_sha256="malformed")),
    ("doc", lambda d: d.update(day="2026-12-08")),
    ("doc", lambda d: d.update(observed=f"{DAY}T15:35:00-05:00")),
    ("doc", lambda d: d["arms"].pop("scan")),
    ("doc", lambda d: d["verified_slots"].append("15:30")),
    ("doc", lambda d: d["verified_slots"].remove("15:30")),
    ("doc", lambda d: d["sources"].pop(next(iter(d["sources"])))),
    ("doc", lambda d: d["sources"].update({next(iter(d["sources"])): "not-a-hash"})),
    ("raw", lambda r: r["result"]["arms"]["scan"]["position"].update(qty=True)),
    ("raw", lambda r: r["result"]["arms"]["scan"].update(position=None)),
    ("raw", lambda r: r.update(status="partial")),
    ("raw", lambda r: r.update(slot="09:45")),
])
def test_native_rejects_inconsistent_evidence_even_with_recomputed_hashes(tmp_path, edit):
    local, *_ = publish(tmp_path, edit=edit)
    result = readback(local, DAY, CLOSE)
    assert result["status"] == "unavailable" and not result["arms"]


@pytest.mark.parametrize("target", ["manifest", "report", "first", "last"])
@pytest.mark.parametrize("missing", [False, True])
def test_native_missing_or_changed_file_never_silently_means_flat(tmp_path, target, missing):
    local, report, manifest, sources = publish(tmp_path)
    file = {"manifest": manifest, "report": report, "first": sources[0], "last": sources[-1]}[target]
    if missing:
        file.unlink()
    elif target == "manifest":
        doc = json.loads(file.read_bytes())
        del doc["paired"]
        put_file(file, doc)
    else:
        file.write_bytes(file.read_bytes() + b" ")
    result = readback(local, DAY, CLOSE)
    assert result["status"] == "unavailable" and result["issues"] and not result["arms"]


@pytest.mark.parametrize("style", ["legacy", "compact"])
def test_historical_review_only_status_cannot_override_failed_native_binding(tmp_path, style):
    local, path, doc = archive(tmp_path, style)
    put_file(local / "stock-audit/close-review-20261209/pair-status.json", doc)
    path.unlink()
    assert readback(local, DAY, CLOSE)["arms"] == EXPECTED
    _, path, *_ = publish(tmp_path, edit=("entry", {"state": "failed"}))
    path.unlink()
    result = readback(local, DAY, CLOSE)
    assert result["status"] == "unavailable" and result["issues"] and not result["arms"]
