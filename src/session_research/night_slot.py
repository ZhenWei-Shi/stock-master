"""One claim per scheduled night observation, including interrupted observations."""
from datetime import datetime, timedelta
from hashlib import sha256
import json

from ..factor_lab.publication import publish_json
from .alert_history import STAMP, annotate_alerts
from .market import ET, parse_stamp


def window(now):
    if now.utcoffset() is None:
        raise ValueError("timezone required")
    now = now.astimezone(ET)
    slot = (now - timedelta(minutes=45)).replace(minute=45, second=0, microsecond=0)
    if slot.hour not in (21, 0, 3, 6, 8) or now >= slot + timedelta(minutes=30):
        return None
    return slot


def archive(output, now, row):
    path = output / "risk" / row["trade_date"] / (now.strftime(STAMP) + ".json")
    if path.resolve() != path.absolute():
        raise ValueError("redirected risk archive")
    annotate_alerts(path, row)
    publish_json(path, row)
    summary = {k: v for k, v in row.items()
               if k not in ("reference_quotes", "quote_rejections", "trade_window")}
    if "trade_window" in row:
        summary["trade_window"] = {k: v for k, v in row["trade_window"].items() if k != "by_feed"}
    return {**summary, "prices": {k: row["prices"][k] for k in row["new_alerts"]}, "path": str(path)}


def _matches(directory, slot):
    if directory.resolve() != directory.absolute():
        raise ValueError("redirected observation history")
    if not directory.exists():
        return []
    result = []
    for path in directory.iterdir():
        if path.suffix != ".json":
            continue
        try:
            stamp = datetime.strptime(path.stem, STAMP).astimezone(ET)
        except ValueError:
            continue  # Alert history separately diagnoses unrelated malformed files.
        if slot <= stamp < slot + timedelta(minutes=30):
            if not path.is_file() or path.resolve() != path.absolute():
                raise ValueError("invalid previous observation")
            result.append(path)
    return result


def once(output, now, observe):
    """Called with the archive lock held. Never retry an uncertain observation."""
    slot = window(now)
    if slot is None:
        return {"status": "outside_window"}
    day = str(slot.date() + timedelta(days=int(slot.hour == 21)))
    directory = output / "night-claims" / day
    marker = directory / (slot.strftime("%H%M") + ".json")
    done = marker.with_suffix(".done")
    if any(p.resolve() != p.absolute() for p in (marker, done)):
        raise ValueError("redirected night claim")
    identity = dict(trade_date=day, slot_et=slot.isoformat(), mode="night")
    old = _matches(output / "risk" / day, slot)
    failures = _matches(output / "failures" / str(slot.date()), slot)
    if len(old) > 1 or failures:
        return dict(identity, status="uncertain", reason="prior_failure_or_multiple_receipts")
    if marker.exists() or done.exists():
        if (not marker.is_file() or not done.is_file() or not old
                or json.loads(marker.read_bytes()) != identity
                or json.loads(done.read_bytes()) != dict(identity, sha256=sha256(old[0].read_bytes()).hexdigest())):
            return dict(identity, status="uncertain", reason="interrupted_or_changed_observation")
    if old:
        row = json.loads(old[0].read_bytes())
        stamp = parse_stamp(row["observed_at"])
        if (row["trade_date"] != day or stamp.strftime(STAMP) != old[0].stem or stamp > now
                or row["status"] not in ("checked", "partial")):
            return dict(identity, status="uncertain", reason="invalid_previous_observation")
        return dict(identity, status="already_recorded", prior_status=row["status"], path=str(old[0]),
                    new_alerts=[], new_missing=[], new_unobserved=[], new_issues=[])
    publish_json(marker, identity)
    row = observe()
    if row["trade_date"] != day or parse_stamp(row["observed_at"]) != now:
        raise ValueError("observation window mismatch")
    result = archive(output, now, row)
    path = output / "risk" / day / (now.strftime(STAMP) + ".json")
    publish_json(done, dict(identity, sha256=sha256(path.read_bytes()).hexdigest()))
    return result
