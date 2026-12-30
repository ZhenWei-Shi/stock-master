"""Sensitivity check for breakouts, keeping the closing cross out of after-hours volume."""
from datetime import date, datetime, timedelta
from statistics import mean

from ..factor_lab.publication import publish_json
from ..kline_rules import sha256
from .inputs import read
from .market import ET, parse_stamp, positive


# SIP tape identifies the listing market (SEC release 34-78567). Trade
# participant codes are CTS N for NYSE and UTP Q for Nasdaq. Tape B covers
# several listing markets and doesn't identify a primary venue on its own.
PRIMARY_BY_TAPE = {"A": "N", "C": "Q"}


def _volume(trade):
    volume = positive(trade.get("volume"))
    if not float(volume).is_integer():
        raise ValueError("invalid closing trade size")
    return volume


def _validate_print(trade, close):
    if not isinstance(trade, dict) or not isinstance(trade.get("time"), str):
        raise ValueError("invalid closing trade")
    if not close <= parse_stamp(trade["time"]) < close + timedelta(minutes=1):
        raise ValueError("out-of-window closing trade")
    positive(trade.get("price"))
    _volume(trade)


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
                if not isinstance(codes, list) or not all(isinstance(c, str) and len(c) == 1 for c in codes):
                    raise ValueError("invalid closing trade conditions")
                if "6" not in codes or "M" in codes:
                    continue
                item = dict(volume=trade["s"], price=trade["p"], time=trade["t"],
                            exchange=trade["x"], tape=trade.get("z"))
                _validate_print(item, close)
                prints[symbol].append(item)
        token = data.get("next_page_token")
        if not token:
            return prints
        if token in pages:
            raise ValueError("repeated closing-trade cursor")
        pages.add(token)
        args["page_token"] = token
    raise ValueError("incomplete closing-trade pages")


def _primary_volumes(prints):
    """Require exactly one listing-market cross each day on one verified tape."""
    if len(prints) != 21:
        return None
    tape = None
    volumes = []
    for day in prints:
        if not isinstance(day, list) or not day:
            return None
        primary = []
        for trade in day:
            if not isinstance(trade, dict):
                return None
            # A legacy archive without tape cannot establish listing identity,
            # even when only a single market center sent condition 6.
            venue = trade.get("exchange")
            if not isinstance(venue, str) or len(venue) != 1 or not "A" <= venue <= "Z":
                return None
            if tape is None:
                tape = trade.get("tape")
            if not isinstance(tape, str) or tape not in PRIMARY_BY_TAPE or trade.get("tape") != tape:
                return None
            if venue == PRIMARY_BY_TAPE[tape]:
                primary.append(trade)
        if len(primary) != 1:
            return None
        volumes.append(_volume(primary[0]))
    return volumes


def ratio_check(row, prints):
    """Recover the prior 20-session mean from the frozen continuous-session ratio."""
    if row["relative_regular"] is None:
        return None
    cross = _primary_volumes(prints)
    if cross is None:
        return None
    current = positive(row["regular"]["volume"])
    prior = current / positive(row["relative_regular"])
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
        for d in dates:
            close = datetime.combine(d, calendar[d][1], ET)
            for trades in series[str(d)].values():
                for trade in trades:
                    _validate_print(trade, close)
    else:
        series = {str(d): closing_prints(market, names, datetime.combine(d, calendar[d][1], ET))
                  for d in dates}
        publish_json(path, dict(date=str(day), sessions=series, sessions_sha256=binding,
                                observed_et=datetime.now(ET).isoformat(),
                                convention="SIP condition 6, excluding M, first minute after continuous trading. "
                                           "All centers retained. Ratio uses one primary print per session "
                                           "on a consistent tape (A: N, C: Q), otherwise unknown."))
    return {s: ratio_check(segments["stocks"][s], [series[str(d)][s] for d in dates]) for s in names}
