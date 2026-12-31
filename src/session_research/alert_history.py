"""Nightly notifications use the last confirmed state of each independent signal."""
from datetime import datetime
import math

from .inputs import read
from .market import ET, parse_stamp, positive


STAMP = "%Y%m%dT%H%M%S%z"


def _signals(tick):
    # Use the monitor's verdicts. Only a priced, explicitly listed strike can clear a hit.
    if not isinstance(tick, dict):
        raise ValueError("invalid alert record")
    if "price" in tick:
        positive(tick["price"])
    strikes, hits = tick.get("strikes", {}), tick["short_put_at_or_below"]
    move, change = tick["move_alert"], tick["change"]
    if (not isinstance(strikes, dict) or not isinstance(hits, list)
            or not all(isinstance(label, str) and ("strikes" not in tick or label in strikes) for label in hits)
            or not isinstance(move, bool) or type(change) not in (int, float)
            or not math.isfinite(change) or (move and not change)):
        raise ValueError("invalid alert record")
    for strike in strikes.values():
        positive(strike)
    direction = (1 if change > 0 else -1) if move else 0
    return direction, set(hits)


def _receipt(path, day):
    if path.resolve() != path.absolute():
        raise ValueError("redirected alert history")
    doc = read(path)
    if (not isinstance(doc, dict) or doc.get("trade_date") != day
            or not isinstance(doc.get("prices"), dict) or not isinstance(doc.get("missing"), dict)
            or doc["prices"].keys() & doc["missing"].keys()):
        raise ValueError("invalid alert history")
    if "observed_at" in doc:
        stamp = doc["observed_at"]
        if not isinstance(stamp, str) or parse_stamp(stamp).strftime(STAMP) != path.stem:
            raise ValueError("mismatched alert timestamp")
    for key in ("issues", "unobserved"):
        values = doc.get(key, [])
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise ValueError("invalid coverage history")
    # Validate the whole receipt before updating any symbol.
    return doc, {symbol: _signals(tick) for symbol, tick in doc["prices"].items()}


def annotate_alerts(path, row):
    """Fold the current trade date's small archive under the existing research lock."""
    directions, active = {}, {}
    previous = {"prices": {}, "missing": {}}
    invalid = False
    for earlier in sorted(path.parent.glob("*.json")):
        try:
            stamp = datetime.strptime(earlier.stem, STAMP).astimezone(ET)
            if stamp.strftime(STAMP) != earlier.stem:
                raise ValueError("invalid archive timestamp")
            if earlier.name >= path.name:
                continue
            doc, signals = _receipt(earlier, row["trade_date"])
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
            invalid = True
            continue
        previous = doc
        for symbol, (direction, hits) in signals.items():
            tick = doc["prices"][symbol]
            # Older alert-only summaries establish hits but cannot prove a recovery.
            if direction or "price" in tick:
                directions[symbol] = direction
            known = active.setdefault(symbol, set())
            if "price" in tick:
                known.difference_update(tick.get("strikes", {}))
            known.update(hits)

    if invalid:
        row["status"] = "partial"
        row["issues"].append("overnight alert history incomplete: invalid prior receipt")
    changes, continuing = [], []
    for symbol in dict.fromkeys(row["alerts"]):
        direction, hits = _signals(row["prices"][symbol])
        prior = previous["prices"].get(symbol)
        if hits - active.get(symbol, set()) or (direction and direction != directions.get(symbol)):
            changes.append(symbol)
        elif prior is None or hits - set(prior["short_put_at_or_below"]):
            continuing.append(symbol)
    row["new_alerts"] = changes
    row["recovered_ongoing_alerts"] = continuing
    row["new_missing"] = sorted(row["missing"].keys() - previous["missing"].keys())
    row["new_issues"] = sorted(set(row["issues"]) - set(previous.get("issues", [])))
    row["new_unobserved"] = sorted(set(row.get("unobserved", [])) - set(previous.get("unobserved", [])))
