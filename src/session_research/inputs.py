"""Only consume dated, verified receipts. No write access to the trading paths required."""
from datetime import date, time, timedelta, timezone
import hashlib
import json
import re

from .market import parse_stamp

FRIES = r"\.local/friestrader/account-\d{8}T\d{6}Z(?:-research)?\.json"
PAPER = "https://paper-api.alpaca.markets"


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


def _research_calendar(local, now):
    # Only trust the close window's hash-bound copy. Do not pick an unbound file
    # by mtime, skip a corrupt receipt or reuse a pre-retirement broker calendar.
    for days in range(5):
        day = now.date() - timedelta(days=days)
        if (local / "stock-windows" / str(day) / "audit_close/receipt.json").is_file():
            snap = source(local, receipt(local, day), "fries", FRIES)
            if snap.get("status") != "RETIRED_RESEARCH":
                raise ValueError("no bound research calendar")
            return snap
    raise ValueError("no recent closing receipt for research calendar")


def schedule(local, now):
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
