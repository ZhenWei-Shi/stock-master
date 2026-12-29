"""Quote references and delayed tape evidence. Neither can create a risk price."""
from datetime import datetime, time, timedelta
from http.client import HTTPException
from urllib.error import HTTPError

from .market import ET, parse_stamp, positive, session


MAX_AGE = timedelta(minutes=35)
DELAY = timedelta(minutes=15)
FETCH_ERRORS = (OSError, HTTPException, AttributeError, KeyError, TypeError, ValueError, OverflowError)


class TapeError(ValueError):
    """Safe fixed diagnostics, unlike arbitrary provider exceptions."""


def failure(exc):
    # No request URLs, authorization headers or raw server messages in receipts.
    if isinstance(exc, TapeError):
        return str(exc)
    return f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__


def latest(market, kind, symbols, feed):
    try:
        rows = market.get(kind + "/latest", symbols, feed=feed)[kind]
        if not isinstance(rows, dict) or not rows.keys() <= symbols:
            return {}, "invalid response"
        return rows, None
    except FETCH_ERRORS as exc:
        return {}, failure(exc)


def checked_time(tick, now, calendar, target):
    if not isinstance(tick, dict) or not isinstance(tick.get("t"), str):
        raise ValueError("missing timestamp")
    try:
        stamp = parse_stamp(tick["t"])
    except (ValueError, OverflowError):
        raise ValueError("invalid timestamp") from None
    day, segment = session(stamp, calendar)
    age = now - stamp
    detail = f"{stamp.isoformat()} ({int(age.total_seconds())}s, {segment})"
    if (day != target or segment not in ("overnight", "pre")
            or (day, segment) != session(now, calendar)):
        raise ValueError("wrong session: " + detail)
    if age < timedelta(0):
        raise ValueError("future: " + detail)
    if age > MAX_AGE:
        raise ValueError("stale: " + detail)
    return stamp, segment, age


def _quote(tick, now, calendar, target, feed):
    stamp, segment, age = checked_time(tick, now, calendar, target)
    bid, ask, bs, size = (positive(tick.get(k)) for k in ("bp", "ap", "bs", "as"))
    if bid > ask:
        raise ValueError("crossed quote")
    return dict(timestamp=stamp.isoformat(), session=segment, age_seconds=int(age.total_seconds()),
                feed=feed, indicative=feed == "overnight", bid=bid, ask=ask,
                bid_size=bs, ask_size=size, spread_bps=round(20000 * ((ask - bid) / (ask + bid)), 2))


def _quotes(market, missing, feeds, now, calendar, target, issues):
    quotes, rejected = {}, {}
    for feed in feeds:
        needed = set(missing) - quotes.keys()
        if not needed:
            break
        ticks, error = latest(market, "quotes", needed, feed)
        if error:
            issues.append(f"{feed} quotes/latest: {error}")
            continue
        for sym in sorted(needed):
            try:
                quotes[sym] = _quote(ticks[sym], now, calendar, target, feed)
            except (KeyError, ValueError, OverflowError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "absent or invalid quote"
                rejected.setdefault(sym, []).append(f"{feed}: {reason}")
    return quotes, rejected


def _tape(market, symbols, feed, start, end):
    # The limit is shared across symbols. An unfinished page is never evidence of no trades.
    params = dict(feed=feed, start=start.isoformat(), end=end.isoformat(), limit=10000, sort="asc")
    counts = {s: dict(prints=0, odd_lots=0) for s in sorted(symbols)}
    seen = set()
    for _ in range(4):
        data = market.get("trades", symbols, **params)
        batch = data["trades"]
        if not isinstance(batch, dict) or not batch.keys() <= symbols:
            raise TapeError("invalid tape")
        for sym, rows in batch.items():
            if not isinstance(rows, list):
                raise TapeError("invalid trade list")
            for tick in rows:
                if (not isinstance(tick, dict) or not isinstance(tick.get("t"), str)
                        or not start <= parse_stamp(tick["t"]) <= end
                        or not isinstance(tick.get("c"), list)
                        or not all(isinstance(c, str) for c in tick["c"])):
                    raise TapeError("invalid print")
                positive(tick["p"])
                positive(tick["s"])
                counts[sym]["prints"] += 1
                counts[sym]["odd_lots"] += int("I" in tick["c"])
        token = data.get("next_page_token")
        if token is None:
            return counts
        if not isinstance(token, str) or not token or token in seen:
            raise TapeError("invalid cursor")
        seen.add(token)
        params["page_token"] = token
    raise TapeError("incomplete tape")


def _history(market, missing, now, target, issues):
    opening = datetime.combine(target - timedelta(days=1), time(21), ET)
    start, end = max(now - MAX_AGE, opening), now - DELAY
    by_feed, groups = {}, {}
    if start <= end:
        for feed in ("sip", "boats"):
            try:
                by_feed[feed] = _tape(market, set(missing), feed, start, end)
            except FETCH_ERRORS as exc:
                issues.append(f"{feed} trade history: {failure(exc)}")
    for sym in sorted(missing):
        rows = [counts[sym] for counts in by_feed.values()]
        if len(rows) != 2:
            state = "unknown"
        elif not any(row["prints"] for row in rows):
            state = "no_print_in_window"
        elif all(row["prints"] == row["odd_lots"] for row in rows):
            state = "odd_lots_only"
        else:
            state = "other_prints_unresolved"
        groups.setdefault(state, []).append(sym)
    return dict(start=start.isoformat() if start <= end else None, end=end.isoformat() if start <= end else None,
                by_feed=by_feed, groups=groups)


def explain(market, missing, feeds, now, calendar, target, issues):
    quotes, rejected = _quotes(market, missing, feeds, now, calendar, target, issues)
    result = dict(reference_quotes=quotes, quote_rejections=rejected,
                  quote_only=sorted(quotes), quote_only_count=len(quotes),
                  unobserved=sorted(set(missing) - quotes.keys()), unobserved_count=len(missing) - len(quotes))
    if missing and session(now, calendar)[1] == "overnight":
        result["trade_window"] = _history(market, missing, now, target, issues)
    return result
