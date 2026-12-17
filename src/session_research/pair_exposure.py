"""Read the two frozen closing-report formats used by the paired short-put experiment."""
from datetime import date, datetime, time, timedelta, timezone
from pathlib import PurePosixPath
import hashlib
import json
import re

from .inputs import read
from .market import ET, SYMBOL, parse_stamp


ARMS = ("fixed_tlt", "scan")
OCC = re.compile(r"([A-Z][A-Z0-9.\-]*?)(\d{6})([CP])(\d{8})")


def _closing_view(day, slot, stamp, arms, previous, start):
    if day != str(previous) or not isinstance(stamp, str):
        raise ValueError("missing or mismatched report date or timestamp")
    observed = parse_stamp(stamp)
    if slot != start.strftime("%H:%M") or not start <= observed < start + timedelta(minutes=5):
        raise ValueError("observation is outside the final paired monitoring slot")
    if not isinstance(arms, dict):
        raise ValueError("missing arm map")
    return arms


def _source_arms(local, sources, previous, start):
    # Compact reports cite raw recordings. Read only the registered closing slot.
    prefix = start.astimezone(timezone.utc).strftime("%Y%m%dT%H")
    records = []
    if not isinstance(sources, dict):
        raise ValueError("missing receipt source map")
    for name, digest in sources.items():
        path = PurePosixPath(name.replace("\\", "/"))
        if path.parent.as_posix() != ".local/tlt-pair/forward/receipts":
            raise ValueError("unexpected paired receipt source")
        match = re.fullmatch(prefix + r"(\d{2})\d{2}\d{0,7}Z\.json", path.name)
        if match and start.minute <= int(match[1]) < start.minute + 5:
            records.append((path.name, digest))
    if len(records) != 1:
        raise ValueError("missing or ambiguous final source receipt")
    name, digest = records[0]
    raw = (local / "tlt-pair" / "forward" / "receipts" / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("closing source receipt hash mismatch")
    record = json.loads(raw)
    if (not isinstance(record, dict) or record.get("day") != str(previous)
            or record.get("slot") != start.strftime("%H:%M") or record.get("status") not in ("recorded", "partial")):
        raise ValueError("invalid final source receipt")
    result = record.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("arms"), dict):
        raise ValueError("final source receipt has no arm map")
    return result["arms"], record["status"] == "partial" or result.get("gaps") != {}


def _short_put(arms, arm, previous):
    book = arms.get(arm)
    if not isinstance(book, dict) or "position" not in book:
        raise ValueError("missing position field")
    pos = book["position"]
    if pos is None:
        return None
    if not isinstance(pos, dict) or type(pos.get("qty")) is not int or pos["qty"] <= 0:
        raise ValueError("invalid spread or quantity")
    sym = pos.get("underlying")
    if not isinstance(sym, str) or not SYMBOL.fullmatch(sym) or (arm == "fixed_tlt" and sym != "TLT"):
        raise ValueError("invalid underlying for this arm")
    if not isinstance(pos.get("expiry"), str):
        raise ValueError("missing expiry")
    expiry = date.fromisoformat(pos["expiry"])
    if expiry <= previous:
        raise ValueError("expired spread requires settlement evidence")
    strikes = []
    for leg in ("short_sym", "long_sym"):
        code = pos.get(leg)
        match = OCC.fullmatch(code) if isinstance(code, str) else None
        if (not match or match[1] != sym or match[2] != expiry.strftime("%y%m%d")
                or match[3] != "P" or int(match[4]) == 0):
            raise ValueError("invalid or conflicting " + leg)
        strikes.append(int(match[4]) / 1000)
    if strikes[0] <= strikes[1]:
        raise ValueError("put spread strikes reversed or equal")
    return sym, strikes[0], strikes[1], expiry, pos["qty"]


def paired_puts(local, previous, close):
    """Return verified short strikes per arm and explicit issues for unresolved exposure."""
    path = local / "stock-audit" / ("close-" + previous.strftime("%Y%m%d")) / "pair-status.json"
    start = datetime.combine(previous, time(13, 5) if close == time(13) else time(15, 30), ET)
    try:
        doc = read(path)
        if not isinstance(doc, dict):
            raise ValueError("closing report is not an object")
        views = []
        partial = False
        if "last" in doc or "report_day" in doc:
            last = doc.get("last")
            if doc.get("report_day") != str(previous) or not isinstance(last, dict):
                raise ValueError("legacy report day or last snapshot unavailable")
            if doc.get("rule") != "put-pair-v1":
                raise ValueError("legacy report has an unrecognized paired strategy")
            views.append(_closing_view(last.get("day"), last.get("slot"), last.get("observed"),
                                       last.get("arms"), previous, start))
            partial = last.get("gaps") != {}
        if any(k in doc for k in ("as_of", "last_et", "arms")):
            if doc.get("read_only") is not True:
                raise ValueError("compact report lacks read-only confirmation")
            if type(doc.get("observations")) is not int or doc["observations"] < 1:
                raise ValueError("compact report has no verified observations")
            views.append(_closing_view(doc.get("as_of"), start.strftime("%H:%M"), doc.get("last_et"),
                                       doc.get("arms"), previous, start))
            raw_arms, raw_partial = _source_arms(local, doc.get("sources"), previous, start)
            views.append(raw_arms)
            partial = partial or raw_partial
        if not views:
            raise ValueError("unrecognized closing report format")
    except (ValueError, OSError) as exc:
        reason = type(exc).__name__ if isinstance(exc, OSError) else str(exc)
        return {}, ["paired shadow positions unavailable: " + reason]

    issues = ["paired shadow: unresolved gaps in final observation"] if partial else []
    if any(set(view) - set(ARMS) for view in views):
        issues.append("paired shadow: unknown additional arm")
    positions = {}
    for arm in ARMS:
        try:
            values = [_short_put(view, arm, previous) for view in views]
            if any(value != values[0] for value in values[1:]):
                raise ValueError("closing sources disagree")
            if values[0] is not None:
                positions[arm] = values[0][:2]
        except ValueError as error:
            issues.append("paired shadow " + arm + ": " + str(error))
    return positions, issues
