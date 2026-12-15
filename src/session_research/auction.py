"""Sensitivity check for breakouts, keeping the closing cross out of after-hours volume."""
from datetime import date, datetime, timedelta
from statistics import mean

from ..factor_lab.publication import publish_json
from ..kline_rules import sha256
from .inputs import read
from .market import ET, parse_stamp, positive


def closing_prints(market, names, close):
    """Look for the SIP market-center closing trade, never the duplicate 'M' message."""
    stop = close + timedelta(minutes=1)
    args = dict(feed="sip", start=close.isoformat(),
                end=(stop - timedelta(microseconds=1)).isoformat(), limit=10000)
    prints = {s: [] for s in names}
    pages = set()
    for _ in range(20):
        data = market.get("trades", names, **args)
        for symbol, trades in data["trades"].items():
            for trade in trades:
                codes = trade["c"]
                if "6" not in codes or "M" in codes:
                    continue
                if not close <= parse_stamp(trade["t"]) < stop:
                    raise ValueError("out-of-window closing trade")
                size = positive(trade["s"])
                if not float(size).is_integer():
                    raise ValueError("invalid closing trade size")
                prints[symbol].append(dict(volume=size, price=positive(trade["p"]),
                                           time=trade["t"], exchange=trade["x"]))
        token = data.get("next_page_token")
        if not token:
            return prints
        if token in pages:
            raise ValueError("repeated closing-trade cursor")
        pages.add(token)
        args["page_token"] = token
    raise ValueError("incomplete closing-trade pages")


def ratio_check(row, prints):
    """Recover the prior 20-session mean from the frozen continuous-session ratio."""
    if row["relative_regular"] is None or len(prints) != 21 or any(len(p) != 1 for p in prints):
        return None
    current = positive(row["regular"]["volume"])
    prior = current / positive(row["relative_regular"])
    cross = [positive(p[0]["volume"]) for p in prints]
    return (current + cross[-1]) / (prior + mean(cross[:-1]))


def closing_check(day, names, segments, calendar, market, output):
    if not names:
        return {}
    dates = [date.fromisoformat(d) for d in segments["previous_dates"]] + [day]
    if len(dates) != 21 or dates != sorted(d for d in calendar if d <= day)[-21:]:
        raise ValueError("closing calendar mismatch")
    path = output / "closing_prints" / (str(day) + ".json")
    binding = sha256(output / "sessions" / path.name)
    if path.is_file():
        saved = read(path)
        series = saved["sessions"]
        if (saved["date"] != str(day) or saved["sessions_sha256"] != binding
                or sorted(series) != [str(d) for d in dates]
                or any(set(v) != set(names) for v in series.values())):
            raise ValueError("closing evidence mismatch")
    else:
        series = {str(d): closing_prints(market, names, datetime.combine(d, calendar[d][1], ET))
                  for d in dates}
        publish_json(path, dict(date=str(day), sessions=series, sessions_sha256=binding,
                                observed_et=datetime.now(ET).isoformat(),
                                convention="SIP condition 6, excluding M, first minute after continuous trading"))
    return {s: ratio_check(segments["stocks"][s], [series[str(d)][s] for d in dates]) for s in names}
