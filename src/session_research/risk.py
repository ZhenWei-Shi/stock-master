"""Monitor the last frozen exposure; the only remote operations are market-data reads."""
from datetime import date, time
from decimal import Decimal
import math
import re

from .coverage import FETCH_ERRORS, checked_time, explain, failure, latest
from .inputs import FRIES, account, receipt, source
from .market import SYMBOL, daily_row, positive, session
from .pair_exposure import coverage as pair_coverage, paired_puts


INDEPENDENT = {"A", "B", "SPY_BUY_HOLD", "SPY_RISK", "SECTOR_EQUAL", "CASH"}
INDEPENDENT_RULES = "8b90a020a9fd6833b8f2ef9cba6befda5b84394c1e591a206b4fb4f7123edd9e"


def _independent_symbols(previous, status):
    """Verify every book's identity before considering the date or any holdings."""
    if (not isinstance(status, dict) or status.get("mode") != "local_paper"
            or status.get("initialized") is not True or status.get("rules_hash") != INDEPENDENT_RULES
            or not isinstance(status.get("books"), dict) or set(status["books"]) != INDEPENDENT
            or not isinstance(status.get("closes"), list)):
        raise ValueError("invalid independent snapshot")
    books = status["books"]
    if any(not isinstance(b, dict) or b.get("code") != code or not isinstance(b.get("positions"), dict)
           for code, b in books.items()):
        raise ValueError("invalid independent book")
    closes = status["closes"]
    if not closes:
        return set(), [f"Independent books excluded: no close history for {previous}"]
    if not isinstance(closes[-1], dict) or not isinstance(closes[-1].get("session"), str):
        raise ValueError("invalid independent close")
    cutoff = date.fromisoformat(closes[-1]["session"])
    if cutoff > previous or str(cutoff) != closes[-1]["session"]:
        raise ValueError("invalid independent close date")
    symbols, excluded = set(), []
    for code, book in sorted(books.items()):
        stamp = book.get("last_close")
        if not isinstance(stamp, str) or date.fromisoformat(stamp).isoformat() != stamp or stamp > str(cutoff):
            raise ValueError("inconsistent independent close dates")
        if stamp != str(cutoff):
            excluded.append(code)
        for sym, qty in book["positions"].items():
            if (not isinstance(sym, str) or not SYMBOL.fullmatch(sym) or type(qty) not in (int, float)
                    or not math.isfinite(qty) or qty < 0):
                raise ValueError("invalid independent position")
            if qty and stamp == str(cutoff):
                symbols.add(sym)
    if cutoff == previous:
        if excluded:
            return symbols, [f"Independent books excluded: no verified close for {previous}: {', '.join(excluded)}"]
        return symbols, []
    last = ", ".join(sorted(symbols)) or "none"
    return set(), [f"Independent books excluded: no verified close for {previous}; "
                   f"last close {cutoff}, last-known symbols only: {last}"]


def exposure(local, previous, close=time(16)):
    record = receipt(local, previous)
    snap = account(local, record)
    # source verifies the second identity for both current and stale books.
    # The post-retirement file is calendar evidence, never a brokerage position.
    fries = source(local, record, "fries", FRIES)
    secondary = [] if fries.get("status") == "RETIRED_RESEARCH" else fries["positions"]
    if (record.get("state") == "partial"
            and record.get("steps", {}).get("status", {}).get("state") == "failed"):
        independent, issues = set(), [f"Independent books excluded: status step failed for {previous}"]
    else:
        books = source(local, record, "status", rf"\.local/stock-windows/{previous}/audit_close/status\.out")
        independent, issues = _independent_symbols(previous, books)
    strikes = {}
    symbols = {"SSO", "SPY"} | independent
    for row in snap["alpaca"]["positions"] + secondary:
        sym = row["symbol"]
        contract = re.fullmatch(r"([A-Z.]+)\d{6}([CP])(\d{8})", sym)
        if contract:
            sym, side, strike = contract.groups()
            if side == "P" and float(row["qty"]) < 0:
                strikes.setdefault(sym, {})["paper-" + row["symbol"]] = int(strike) / 1000
        symbols.add(sym)
    files = snap["files"]
    for name, key in (("claude_fund_book.json", "shares"), ("etf_momentum_book.json", "holdings")):
        symbols.update(s for s, qty in files[name]["data"][key].items() if qty)
    for row in files["options_shadow.json"]["data"]:
        if row["status"] != "open" or row["opened"] == "2026-11-26":
            continue
        sym = row["underlying"]
        symbols.add(sym)
        strikes.setdefault(sym, {})["shadow-" + str(row["id"])] = positive(row["short_strike"])
    positions, incomplete = paired_puts(local, previous, close)
    for arm, (sym, strike) in positions.items():
        symbols.add(sym)
        strikes.setdefault(sym, {})["pair-" + arm] = strike
    return symbols, strikes, issues + incomplete


def exposure_summary(local, day, close):
    """Read the very same bound inputs as night observation, without fetching prices."""
    base = dict(day=str(day), close=close.strftime("%H:%M"))
    try:
        if day.weekday() >= 5 or close not in (time(13), time(16)):
            raise ValueError("invalid closing session")
        symbols, strikes, issues = exposure(local, day, close)
        if (not all(isinstance(s, str) and SYMBOL.fullmatch(s) for s in symbols)
                or not set(strikes) <= symbols
                or not all(positive(k) > 0 for group in strikes.values() for k in group.values())):
            raise ValueError("invalid exposure")
        causes = sorted({"independent_gap" if issue.startswith("Independent books")
                         else "paired_gap" if issue.startswith("paired shadow")
                         else "invalid_exposure" for issue in issues})
        return dict(base, status="partial" if causes else "verified", monitored=len(symbols),
                    independent="partial" if "independent_gap" in causes else "verified", issues=causes)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, OverflowError):
        return dict(base, status="unavailable", monitored=0, independent="unavailable", issues=["invalid_exposure"])


def _trade(tick, now, calendar, target):
    stamp, segment, age = checked_time(tick, now, calendar, target)
    conditions = tick.get("c", [])
    if not isinstance(conditions, list) or not all(isinstance(c, str) for c in conditions):
        raise ValueError("invalid trade conditions")
    if "I" in conditions:
        raise ValueError("odd lot")
    price = positive(tick["p"])
    return dict(timestamp=stamp.isoformat(), session=segment, price=price, age_seconds=int(age.total_seconds()))


def _alerts(trade, reference, strikes):
    price = trade["price"]
    change = price / positive(reference) - 1
    # Alerts are observational. No rule here counts a stop confirmation.
    alerts = [label for label, strike in sorted(strikes.items()) if price <= strike]
    observed, baseline = Decimal(str(price)), Decimal(str(reference))
    return dict(trade, reference=reference,
                change=change, short_put_at_or_below=alerts, strikes=strikes,
                move_alert=abs(observed - baseline) * 100 >= baseline * 2)


def assess(tick, now, calendar, target, reference, strikes):
    return _alerts(_trade(tick, now, calendar, target), reference, strikes)


def _references(market, symbols, previous, close, issues):
    try:
        closes = market.daily(symbols, previous, close)
    except FETCH_ERRORS as exc:
        issues.append("previous close: " + failure(exc))
        return {}
    refs = {}
    for sym in sorted(symbols):
        try:
            refs[sym] = daily_row(closes[sym], previous)["close"]
        except (AttributeError, IndexError, KeyError, ValueError, TypeError, OverflowError):
            issues.append(sym + ": invalid or missing previous close")
    return refs


def observe(local, now, calendar, market):
    target, segment = session(now, calendar)
    if segment not in ("overnight", "pre"):
        return {"status": "outside_session", "date": str(target)}
    previous = max(d for d in calendar if d < target)
    symbols, strikes, issues = exposure(local, previous, calendar[previous][1])
    paired = pair_coverage({label[5:]: (symbol, strike) for symbol, book in strikes.items()
                            for label, strike in book.items() if label.startswith("pair-")},
                           [issue for issue in issues if issue.startswith("paired shadow")])
    refs = _references(market, symbols, previous, calendar[previous][1], issues)
    trades, missing = {}, {}
    feeds = ["delayed_sip", "overnight"] if segment == "overnight" else ["delayed_sip"]
    for feed in feeds:
        needed = symbols - trades.keys()
        if not needed:
            break
        ticks, error = latest(market, "trades", needed, feed)
        if error:
            issues.append(f"{feed} trades/latest: {error}")
            for sym in needed:
                missing.setdefault(sym, []).append(feed + ": " + error)
            continue
        for sym in sorted(needed):
            if sym not in ticks:
                missing.setdefault(sym, []).append(feed + ": no latest trade")
                continue
            try:
                item = _trade(ticks[sym], now, calendar, target)
            except (KeyError, ValueError, TypeError, OverflowError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "invalid trade"
                missing.setdefault(sym, []).append(feed + ": " + reason)
                continue
            trades[sym] = dict(item, feed=feed)
            missing.pop(sym, None)
    coverage = explain(market, missing, feeds, now, calendar, target, issues)
    prices, without_reference = {}, {}
    for sym, trade in trades.items():
        if sym not in refs:
            without_reference[sym] = trade
        else:
            prices[sym] = _alerts(trade, refs[sym], strikes.get(sym, {}))
    for sym in sorted(symbols - refs.keys()):
        missing.setdefault(sym, []).append("invalid or missing previous close")
    unassessed = {sym: sorted(book) for sym, book in strikes.items() if book and sym not in prices}
    return dict(status="partial" if missing or issues else "checked", trade_date=str(target),
                previous=str(previous), observed_at=now.isoformat(), session=segment, **coverage,
                monitored=len(symbols), fresh=len(prices), paired_exposure=paired, trades_without_reference=without_reference,
                prices=prices, missing=missing, issues=issues, exposure_basis="previous close",
                unassessed_puts=unassessed,
                alerts=[s for s, row in prices.items() if row["move_alert"] or row["short_put_at_or_below"]])
