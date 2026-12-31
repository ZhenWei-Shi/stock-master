"""Only consume dated, verified receipts. No write access to the trading paths required."""
from datetime import date, time, timedelta, timezone
import hashlib
import json
import re

from .market import ET, parse_stamp

FRIES = r"\.local/friestrader/account-\d{8}T\d{6}Z(?:-research)?\.json"
PAPER = "https://paper-api.alpaca.markets"

# Same bounded NYSE table as the producer's independent-sim/calendar_data.py.
# https://www.nyse.com/markets/hours-calendars
# A missing row in the frozen research calendar alone never establishes a holiday.
_CLOSED = set((
    "2026-01-01 2026-01-19 2026-02-16 2026-04-03 2026-05-25 2026-06-19 2026-07-03 "
    "2026-09-07 2026-11-26 2026-12-25 2027-01-01 2027-01-18 2027-02-15 2027-03-26 "
    "2027-05-31 2027-06-18 2027-07-05 2027-09-06 2027-11-25 2027-12-24"
).split())
_EARLY = {"2026-11-27", "2026-12-24", "2027-11-26"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source(local, record, step, pattern):
    files = record["steps"][step]["files"]
    keys = [k for k in files if re.fullmatch(pattern, k)]
    if len(keys) != 1 or record["steps"][step]["state"] != "ok":
        raise ValueError("missing or ambiguous " + step + " snapshot")
    path = local.parent / keys[0]
    if path.resolve() != path.absolute() or not path.resolve().is_relative_to(local.resolve()):
        raise ValueError("invalid snapshot path: " + step)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != files[keys[0]]:
        raise ValueError("snapshot hash mismatch: " + step)
    snap = json.loads(raw.decode("utf-8-sig"))
    if step == "fries":
        _verify_fries(local, record, path, snap)
    return snap


def _retirement(local):
    """The two files attest to a flat, irreversible switch. Never open the old account."""
    folder = local / "friestrader"
    marker, lock = folder / "retirement-v1.json", folder / "retirement-v1.lock"
    if not (marker.exists() or lock.exists()):
        return None
    if any(p.resolve() != p.absolute() or not p.is_file() for p in (marker, lock)):
        raise ValueError("incomplete retirement seal")
    raw = marker.read_bytes()
    stamp = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw)
    bindings = read(local / "stock-audit/account-binding.json")
    identity = bindings["new_friestrader_account_id"]
    if (lock.read_bytes() != stamp.encode() or type(doc.get("version")) is not int or doc["version"] != 1
            or doc.get("authorization") != "RETIRE_FRIES_PAPER"
            or not isinstance(identity, str) or not identity.strip() or identity == bindings["old_account_id"]
            or doc.get("binding_id_sha256") != hashlib.sha256(identity.encode()).hexdigest()
            or any(type(doc.get(k)) is not int or doc[k] != 0 for k in ("positions", "orders", "intents"))):
        raise ValueError("invalid retirement seal")
    return parse_stamp(doc["retired_at_utc"]), stamp


def _verify_fries(local, record, path, snap):
    captured = parse_stamp(snap["captured_at_utc"])
    seal = _retirement(local)
    research = path.name.endswith("-research.json")
    prefix = captured.astimezone(timezone.utc).strftime("account-%Y%m%dT%H%M%SZ")
    if (captured.date().isoformat() != record["date_et"] or captured > parse_stamp(record["ended_utc"])
            or path.name != prefix + ("-research.json" if research else ".json")
            or research != bool(seal and captured >= seal[0])):
        raise ValueError("unexpected secondary snapshot date or mode")
    if not research:
        bindings = read(local / "stock-audit/account-binding.json")
        if (snap["endpoint"].rstrip("/") != PAPER or not snap.get("account_id")
                or snap["account_id"] != bindings["new_friestrader_account_id"]
                or snap["account_id"] == bindings["old_account_id"]
                or snap.get("research_only") or snap.get("status", "ACTIVE") != "ACTIVE"):
            raise ValueError("second paper identity mismatch")
        return
    if (snap.get("status") != "RETIRED_RESEARCH" or snap.get("endpoint") != "local://fries-retired"
            or snap.get("read_only") is not True or snap.get("research_only") is not True
            or snap.get("execution_eligible") is not False or "account_id" in snap
            or snap.get("retirement_sha256") != seal[1] or snap.get("currency") != "USD"
            or any(snap.get(k) != [] for k in ("positions", "orders", "activities"))
            or any(type(snap.get(k)) not in (float, int) or snap[k] != 0 for k in ("cash", "equity"))
            or snap.get("calendar_source") != "https://www.nyse.com/markets/hours-calendars"
            or snap.get("clock_source") != "local_system_clock"
            or not isinstance(snap.get("clock"), dict) or snap["clock"].get("timestamp") != snap["captured_at_utc"]
            or captured.date() not in calendar_from(snap["calendar"])):
        raise ValueError("invalid retired research snapshot")


def receipt(local, day):
    path = local / "stock-windows" / str(day) / "audit_close" / "receipt.json"
    if path.resolve() != path.absolute():
        raise ValueError("invalid closing receipt path")
    record = read(path)
    if (record["date_et"] != str(day) or record["phase"] != "audit_close"
            or record["state"] not in ("partial", "completed")
            or parse_stamp(record["ended_utc"]).date() != day):
        raise ValueError("wrong date or unfinished closing window")
    return record


def account(local, record):
    snap = source(local, record, "audit", r"\.local/stock-audit/snapshot-\d{8}T\d{6}Z\.json")
    paper = snap["alpaca"]
    if (snap["read_only"] is not True or paper["endpoint"].rstrip("/") != "https://paper-api.alpaca.markets"
            or paper["account"]["id"] != read(local / "stock-audit/account-binding.json")["old_account_id"]
            or parse_stamp(snap["captured_at_utc"]).date().isoformat() != record["date_et"]):
        raise ValueError("paper identity or observation date mismatch")
    return snap


def calendar_from(rows):
    result = {}
    for row in rows:
        day = date.fromisoformat(row["date"])
        opening, closing = time.fromisoformat(row["open"]), time.fromisoformat(row["close"])
        if day in result or opening != time(9, 30) or closing not in (time(13), time(16)):
            raise ValueError("ambiguous exchange calendar")
        result[day] = opening, closing
    if not result:
        raise ValueError("calendar unavailable")
    return result


def _hours(day):
    if day.year not in (2026, 2027):
        raise ValueError("outside verified NYSE table")
    if day.weekday() >= 5 or str(day) in _CLOSED:
        return None
    return time(9, 30), time(13 if str(day) in _EARLY else 16)


def _check_skip(local, day, now):
    folder = local / "stock-windows" / str(day) / "audit_close"
    path = folder / "receipt.json"
    if path.resolve() != path.absolute():
        raise ValueError("invalid holiday path")
    if not folder.exists():
        return  # Independently known closed day, no window was claimed.
    if not path.is_file() or str(day) not in _CLOSED:
        raise ValueError("unexpected or unfinished holiday window")
    doc = read(path)
    if (not isinstance(doc, dict) or type(doc.get("version")) is not int or doc["version"] != 1
            or doc.get("date_et") != str(day) or doc.get("phase") != "audit_close"
            or doc.get("state") != "holiday_skip" or doc.get("previous_session", False) is not None
            or doc.get("steps") != {} or "paired" in doc
            or not all(isinstance(doc.get(k), str) for k in ("started_utc", "ended_utc"))):
        raise ValueError("invalid holiday closing receipt")
    start, end = parse_stamp(doc["started_utc"]), parse_stamp(doc["ended_utc"])
    if (start.date() != day or end.date() != day or not start <= end <= now
            or not time(17, 15) <= start.time() < time(17, 17) or end.time() >= time(18)):
        raise ValueError("invalid holiday receipt time")


def _research_calendar(local, now):
    # Resolve the exact last due session first. Never search past a failed or
    # missing trading-day close, even if an older snapshot is still fresh.
    today = now.date()
    last_due = today - timedelta(days=int(now.time() < time(17, 15)))
    for offset in range(5):
        day = last_due - timedelta(days=offset)
        if _hours(day) is None:
            _check_skip(local, day, now)
            continue
        if not (local / "stock-windows" / str(day) / "audit_close/receipt.json").is_file():
            raise ValueError("missing required trading-day close")
        record = receipt(local, day)
        if parse_stamp(record["ended_utc"]) > now:
            raise ValueError("closing evidence from the future")
        snap = source(local, record, "fries", FRIES)
        if snap.get("status") != "RETIRED_RESEARCH":
            raise ValueError("no bound research calendar")
        calendar = calendar_from(snap["calendar"])
        target = today + timedelta(days=int(now.time() >= time(21)))
        if not min(calendar) <= day <= target <= max(calendar):
            raise ValueError("outside research calendar coverage")
        for i in range((target - day).days + 1):
            check = day + timedelta(days=i)
            if calendar.get(check) != _hours(check):
                raise ValueError("research calendar conflicts with NYSE table")
        return snap
    raise ValueError("no recent closing receipt for research calendar")


def schedule(local, now):
    if now.utcoffset() is None:
        raise ValueError("missing timezone")
    now = now.astimezone(ET)
    folder = local / "friestrader"
    if (any((folder / name).exists() for name in ("retirement-v1.json", "retirement-v1.lock"))
            or any(folder.glob("account-????????T??????Z-research.json"))):
        snap = _research_calendar(local, now)
    else:
        paths = sorted(folder.glob("account-????????T??????Z.json"))
        if not paths:
            raise ValueError("no account calendar")
        snap = read(paths[-1])
        if snap["endpoint"].rstrip("/") != PAPER:
            raise ValueError("unexpected calendar source")
    if not timedelta(0) <= now - parse_stamp(snap["captured_at_utc"]) < timedelta(days=5):
        raise ValueError("calendar snapshot unavailable or stale")
    calendar = calendar_from(snap["calendar"])
    if not min(calendar) < now.date() < max(calendar):
        raise ValueError("outside broker calendar coverage")
    return calendar
