"""Separate prices and volume by exchange session. Never pool night volume into the core."""
from datetime import datetime, time, timedelta
from statistics import mean

from ..factor_lab.publication import publish_json
from ..kline_market import load_symbols
from .inputs import read
from .market import ET, split_bars


def core_ratio(buckets, dates, calendar):
    """Require all 21 observed regular windows, including shortened trading days."""
    amounts = []
    for day in dates:
        opening, closing = calendar[day]
        expected = (datetime.combine(day, closing) - datetime.combine(day, opening)).seconds // 1800
        row = buckets.get(str(day), {}).get("regular")
        if not row or row["count"] != expected:
            return None
        amounts.append(row["volume"])
    if len(amounts) != 21:
        return None
    return amounts[-1] / mean(amounts[:-1])


def segment_report(day, calendar, market, output):
    path = output / "sessions" / (str(day) + ".json")
    if path.exists():
        data = read(path)
        if data["date"] != str(day) or set(data["stocks"]) != {*load_symbols(), "SPY"}:
            raise ValueError("session receipt mismatch")
        return data
    days = sorted(d for d in calendar if d <= day)[-21:]
    if len(days) != 21 or days[-1] != day:
        raise ValueError("insufficient calendar history")
    opening = datetime.combine(days[0], time(9, 30), ET)
    end = datetime.combine(day, calendar[day][1], ET) - timedelta(seconds=1)
    symbols = {*load_symbols(), "SPY"}
    series = market.bars(symbols, opening, end, "30Min")
    rows = {}
    for symbol, history in sorted(series.items()):
        buckets = split_bars(history, calendar)
        today = buckets.get(str(day), {})
        rows[symbol] = dict(regular=today.get("regular"), overnight=today.get("overnight"),
                            pre=today.get("pre"), relative_regular=core_ratio(buckets, days, calendar))
    report = dict(date=str(day), observed_et=datetime.now(ET).isoformat(), source="SIP 30Min raw",
                  previous_dates=[str(d) for d in days[:-1]], stocks=rows,
                  convention="ET half-open intervals; regular excludes separate 16:00 auction bucket. "
                             "No returned prints means unknown, never zero. Not the official daily close.")
    publish_json(path, report)
    return report
