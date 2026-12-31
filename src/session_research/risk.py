"""Monitor the last frozen exposure; the only remote operations are market-data reads."""
from datetime import date, time
import math
import re

from .coverage import FETCH_ERRORS, checked_time, explain, failure, latest
from .inputs import FRIES, account, receipt, source
from .market import SYMBOL, daily_row, positive, session
from .pair_exposure import coverage as pair_coverage, paired_puts


INDEPENDENT = {"A", "B", "SPY_BUY_HOLD", "SPY_RISK", "SECTOR_EQUAL", "CASH"}
INDEPENDENT_RULES = "8b90a020a9fd6833b8f2ef9cba6befda5b84394c1e591a206b4fb4f7123edd9e"


def _independent_symbols(previous, status):
    """Quarantine a verified, stale six-book snapshot without pricing stale holdings."""
    cutoff = status["closes"][-1]["session"]
    books = status["books"]
    symbols = set()
    for book in books.values():
        if book.get("last_close", cutoff) != cutoff:
            raise ValueError("inconsistent independent close dates")
        for sym, qty in book["positions"].items():
            if (not SYMBOL.fullmatch(sym) or type(qty) not in (int, float)
                    or not math.isfinite(qty) or qty < 0):
                raise ValueError("invalid independent position")
            if qty:
                symbols.add(sym)
    if cutoff == str(previous):
        return symbols, []

    # A late close in a correctly bound status file is distinct from a missing,
    # malformed, wrong-account or tampered source. The latter still fail closed.
    if (date.fromisoformat(cutoff) >= previous or status["mode"] != "local_paper"
            or status["initialized"] is not True or status["rules_hash"] != INDEPENDENT_RULES
            or set(books) != INDEPENDENT
            or any(b["code"] != code or b["last_close"] != cutoff for code, b in books.items())):
        raise ValueError("invalid independent snapshot")
    last = ", ".join(sorted(symbols)) or "none"
    return set(), [f"Independent books excluded: no verified close for {previous}; "
                   f"last close {cutoff}, last-known symbols only: {last}"]


def exposure(local, previous, close=time(16)):
    record = receipt(local, previous)
    snap = account(local, record)
    books = source(local, record, "status", rf"\.local/stock-windows/{previous}/audit_close/status\.out")
    # source verifies the second identity for both current and stale books.
    # The post-retirement file is calendar evidence, never a brokerage position.
    fries = source(local, record, "fries", FRIES)
    secondary = [] if fries.get("status") == "RETIRED_RESEARCH" else fries["positions"]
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
    return dict(trade, reference=reference,
                change=change, short_put_at_or_below=alerts, strikes=strikes,
                move_alert=abs(change) >= .02)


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
    return dict(status="partial" if missing or issues else "checked", trade_date=str(target),
                previous=str(previous), observed_at=now.isoformat(), session=segment, **coverage,
                monitored=len(symbols), fresh=len(prices), paired_exposure=paired, trades_without_reference=without_reference,
                prices=prices, missing=missing, issues=issues, exposure_basis="previous close",
                alerts=[s for s, row in prices.items() if row["move_alert"] or row["short_put_at_or_below"]])
