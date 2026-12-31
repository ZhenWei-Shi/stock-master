"""Read frozen closing evidence for the paired short-put experiment."""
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


def _bound_doc(path, digest, label):
    if path.resolve() != path.absolute():
        raise ValueError(label + " path redirected")
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise ValueError(label + " missing") from None
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(label + " hash mismatch")
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        raise ValueError(label + " is not an object")
    return doc


def _in_slot(name, start):
    prefix = start.astimezone(timezone.utc).strftime("%Y%m%dT%H")
    match = re.fullmatch(prefix + r"([0-5][0-9])[0-5][0-9][0-9]{0,7}Z\.json", name)
    return match and start.minute <= int(match[1]) < start.minute + 5


def _source_arms(local, sources, previous, start):
    # Read only the registered closing slot, never the latest file on disk.
    records = []
    if not isinstance(sources, dict):
        raise ValueError("missing receipt source map")
    for name, digest in sources.items():
        path = PurePosixPath(name.replace("\\", "/"))
        if path.parent.as_posix() != ".local/tlt-pair/forward/receipts":
            raise ValueError("unexpected paired receipt source")
        if _in_slot(path.name, start):
            records.append((path.name, digest))
    if len(records) != 1:
        raise ValueError("missing or ambiguous final source receipt")
    name, digest = records[0]
    record = _bound_doc(local / "tlt-pair/forward/receipts" / name, digest, "closing source receipt")
    if (record.get("day") != str(previous)
            or record.get("slot") != start.strftime("%H:%M") or record.get("status") not in ("recorded", "partial")):
        raise ValueError("invalid final source receipt")
    result = record.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("arms"), dict):
        raise ValueError("final source receipt has no arm map")
    return result["arms"], record["status"] == "partial" or result.get("gaps") != {}


def _review_arms(local, previous, start, have_status):
    # This review is an index, never a position snapshot. Bind both inputs to
    # the same audit before opening the one registered final observation.
    folder = local / "stock-audit" / previous.strftime("close-review-%Y%m%d")
    path = folder / "verification.json"
    if not path.exists():
        if have_status:
            return None
        raise ValueError("missing pair status and close verification")
    if path.resolve() != path.absolute():
        raise ValueError("close verification path redirected")
    proof = read(path)
    if not isinstance(proof, dict):
        raise ValueError("invalid close verification")
    if "paired" not in proof and have_status:
        return None  # Older reviews may contain unrelated aggregate statistics.
    if (proof.get("phase") != "audit_close" or proof.get("decision") != "consume_stock_window"
            or not isinstance(proof.get("nominal"), str)):
        raise ValueError("mismatched close verification")
    nominal = parse_stamp(proof["nominal"])
    receipt = _bound_doc(local / "stock-windows" / str(previous) / "audit_close/receipt.json",
                         proof.get("receipt_sha256"), "close receipt")
    if (receipt.get("date_et") != str(previous) or receipt.get("phase") != "audit_close"
            or receipt.get("state") not in ("completed", "partial") or receipt["state"] != proof.get("state")
            or not isinstance(receipt.get("ended_utc"), str)):
        raise ValueError("wrong or unfinished close receipt")
    end = parse_stamp(receipt["ended_utc"])
    if (not start <= nominal <= end or end.date() != previous
            or proof.get("native_end", receipt["ended_utc"]) != receipt["ended_utc"]):
        raise ValueError("mismatched closing window times")
    check = _bound_doc(folder / "pair-check.json", proof.get("paired"), "paired review")
    return _review_rows(local, check, previous, start)


def _review_rows(local, check, previous, start):
    rows = check.get("rows")
    if (check.get("day") != str(previous) or check.get("sqlite_read_only") is not True
            or not isinstance(rows, list) or not rows or type(check.get("matching_payloads")) is not int
            or check["matching_payloads"] != len(rows)):
        raise ValueError("unverified paired review rows")

    sources, slots = {}, set()
    final = None
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("path"), str)
                or not isinstance(row.get("observed"), str) or not isinstance(row.get("slot"), str)
                or not re.fullmatch(r"[0-9]{2}:[0-9]{2}", row["slot"])):
            raise ValueError("invalid paired review row")
        name = row["path"].replace("\\", "/")
        slot = datetime.combine(previous, time.fromisoformat(row["slot"]), ET)
        stamp = parse_stamp(row["observed"])
        if (slot > start or slot in slots or name in sources or not _in_slot(PurePosixPath(name).name, slot)
                or not isinstance(row.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
                or not slot <= stamp < slot + timedelta(minutes=5)):
            raise ValueError("invalid or duplicate paired review row")
        slots.add(slot)
        sources[name] = row["sha256"]
        if slot == start:
            final = row
    if final is None:
        raise ValueError("missing final paired review row")
    arms, partial = _source_arms(local, sources, previous, start)
    return arms, partial or final.get("gaps") != {}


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
        if path.resolve() != path.absolute():
            raise ValueError("paired status path redirected")
        have_status = path.exists()
        doc = read(path) if have_status else {}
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
        if have_status and not views:
            raise ValueError("unrecognized closing report format")
        review = _review_arms(local, previous, start, have_status)
        if review is not None:
            raw_arms, raw_partial = review
            views.append(raw_arms)
            partial = partial or raw_partial
    except (ValueError, OSError, OverflowError) as exc:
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
