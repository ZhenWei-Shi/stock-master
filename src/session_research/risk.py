"""Monitor the last frozen exposure; the only remote operations are market-data reads."""
from datetime import timedelta
import re
import urllib.error

from .inputs import account, read, receipt, source
from .market import daily_row, parse_stamp, positive, session


def exposure(local, previous):
    record = receipt(local, previous)
    snap = account(local, record)
    books = source(local, record, "status", r"\.local/stock-windows/[\d-]+/audit_close/status\.out")
    fries = source(local, record, "fries", r"\.local/friestrader/account-\d{8}T\d{6}Z\.json")
    if books["closes"][-1]["session"] != str(previous):
        raise ValueError("stale independent books")
    strikes = {}
    incomplete = []
    symbols = {"SSO", "SPY"}
    for book in books["books"].values():
        symbols.update(s for s, qty in book["positions"].items() if qty)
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
    pair = local / "stock-audit" / ("close-" + previous.strftime("%Y%m%d")) / "pair-status.json"
    if pair.exists() and (last := read(pair)["last"])["day"] == str(previous):
        for arm, book in last["arms"].items():
            trade = book["position"]
            if trade:
                sym = trade["underlying"]
                symbols.add(sym)
                strikes.setdefault(sym, {})["pair-" + arm] = int(trade["short_sym"][-8:]) / 1000
    else:
        incomplete.append("paired shadow positions unavailable")
    return symbols, strikes, incomplete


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
    symbols, strikes, issues = exposure(local, previous)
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
