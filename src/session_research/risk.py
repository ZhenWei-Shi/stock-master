"""Monitor the last frozen exposure; the only remote operations are market-data reads."""
from datetime import date, time, timedelta
import math
import re
import urllib.error

from .inputs import account, read, receipt, source
from .market import SYMBOL, daily_row, parse_stamp, positive, session
from .pair_exposure import paired_puts


INDEPENDENT = {"A", "B", "SPY_BUY_HOLD", "SPY_RISK", "SECTOR_EQUAL", "CASH"}
INDEPENDENT_RULES = "8b90a020a9fd6833b8f2ef9cba6befda5b84394c1e591a206b4fb4f7123edd9e"


def _independent_symbols(local, previous, status, fries):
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
    bindings = read(local / "stock-audit/account-binding.json")
    if (fries["endpoint"].rstrip("/") != "https://paper-api.alpaca.markets"
            or not fries["account_id"] or fries["account_id"] != bindings["new_friestrader_account_id"]
            or fries["account_id"] == bindings["old_account_id"]
            or parse_stamp(fries["captured_at_utc"]).date() != previous):
        raise ValueError("second paper identity or observation date mismatch")
    last = ", ".join(sorted(symbols)) or "none"
    return set(), [f"Independent books excluded: no verified close for {previous}; "
                   f"last close {cutoff}, last-known symbols only: {last}"]


def exposure(local, previous, close=time(16)):
    record = receipt(local, previous)
    snap = account(local, record)
    books = source(local, record, "status", rf"\.local/stock-windows/{previous}/audit_close/status\.out")
    fries = source(local, record, "fries", r"\.local/friestrader/account-\d{8}T\d{6}Z\.json")
    independent, issues = _independent_symbols(local, previous, books, fries)
    strikes = {}
    symbols = {"SSO", "SPY"} | independent
    for row in snap["alpaca"]["positions"] + fries["positions"]:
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


def assess(tick, now, calendar, target, reference, strikes):
    stamp = parse_stamp(tick["t"])
    day, segment = session(stamp, calendar)
    age = now - stamp
    if day != target or segment not in ("overnight", "pre") or not timedelta(0) <= age <= timedelta(minutes=35):
        raise ValueError("stale, future or wrong-session price")
    price = positive(tick["p"])
    change = price / positive(reference) - 1
    # Alerts are observational. No rule here counts a stop confirmation.
    alerts = [label for label, strike in sorted(strikes.items()) if price <= strike]
    return dict(timestamp=stamp.isoformat(), session=segment, price=price, reference=reference,
                change=change, short_put_at_or_below=alerts, strikes=strikes,
                move_alert=abs(change) >= .02, age_seconds=int(age.total_seconds()))


def observe(local, now, calendar, market):
    target, segment = session(now, calendar)
    if segment not in ("overnight", "pre"):
        return {"status": "outside_session", "date": str(target)}
    previous = max(d for d in calendar if d < target)
    symbols, strikes, issues = exposure(local, previous, calendar[previous][1])
    closes = market.daily(symbols, previous, calendar[previous][1])
    prices, missing = {}, {}
    feeds = ["delayed_sip", "overnight"] if segment == "overnight" else ["delayed_sip"]
    for feed in feeds:
        needed = symbols - prices.keys()
        if not needed:
            break
        try:
            ticks = market.get("trades/latest", needed, feed=feed)["trades"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as error:
            for sym in needed:
                missing.setdefault(sym, []).append(feed + ": " + type(error).__name__)
            continue
        for sym in sorted(needed):
            try:
                ref = daily_row(closes[sym], previous)
                item = assess(ticks[sym], now, calendar, target, ref["close"], strikes.get(sym, {}))
            except (KeyError, ValueError, TypeError) as error:
                missing.setdefault(sym, []).append(feed + ": " + str(error)[:100])
                continue
            prices[sym] = dict(item, feed=feed)
            missing.pop(sym, None)
    return dict(status="partial" if missing or issues else "checked", trade_date=str(target),
                previous=str(previous), observed_at=now.isoformat(), session=segment,
                monitored=len(symbols), fresh=len(prices),
                prices=prices, missing=missing, issues=issues, exposure_basis="previous close",
                alerts=[s for s, row in prices.items() if row["move_alert"] or row["short_put_at_or_below"]])
