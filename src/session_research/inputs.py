"""Only consume dated, verified receipts. No write access to the trading paths required."""
from datetime import date, time, timedelta
import json
import re

from ..kline_rules import sha256
from .market import parse_stamp


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source(local, record, step, pattern):
    files = record["steps"][step]["files"]
    keys = [k for k in files if re.fullmatch(pattern, k)]
    if len(keys) != 1 or record["steps"][step]["state"] != "ok":
        raise ValueError("missing or ambiguous " + step + " snapshot")
    path = local.parent / keys[0]
    if not path.resolve().is_relative_to(local.resolve()) or sha256(path) != files[keys[0]]:
        raise ValueError("snapshot hash mismatch: " + step)
    return read(path)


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


def schedule(local, now):
    # Account GET snapshots include the prior six weeks and future exchange sessions.
    paths = sorted((local / "friestrader").glob("account-????????T??????Z.json"))
    if not paths:
        raise ValueError("no account calendar")
    snap = read(paths[-1])
    if snap["endpoint"].rstrip("/") != "https://paper-api.alpaca.markets":
        raise ValueError("unexpected calendar source")
    if not timedelta(0) <= now - parse_stamp(snap["captured_at_utc"]) < timedelta(days=5):
        raise ValueError("calendar snapshot unavailable or stale")
    calendar = calendar_from(snap["calendar"])
    if not min(calendar) < now.date() < max(calendar):
        raise ValueError("outside broker calendar coverage")
    return calendar
