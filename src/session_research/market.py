"""Validated market-data GETs and New York session boundaries."""
from datetime import date, datetime, time, timedelta, timezone
import json
import math
import os
import re
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = timezone.utc
SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,14}")
CUTOVER = date(2026, 12, 6)


def parse_stamp(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.utcoffset() is None:
        raise ValueError("missing timezone")
    return stamp.astimezone(ET)


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("nonpositive or nonfinite market value")
    return value


def session(stamp, calendar):
    """Use the trade date, not the local calendar date of the previous evening."""
    if stamp.utcoffset() is None:
        raise ValueError("missing timezone")
    stamp = stamp.astimezone(ET)
    wall = stamp.time()
    day = stamp.date() + timedelta(days=int(wall >= time(21)))
    if day not in calendar or time(20) <= wall < time(21):
        return day, "closed"
    opening, closing = calendar[day]
    if wall >= time(21) or wall < time(4):
        return day, "overnight" if day > CUTOVER else "closed"
    if wall < opening:
        return day, "pre"
    return day, "regular" if wall < closing else "after"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Market:
    def __init__(self):
        self.headers = {"APCA-API-KEY-ID": os.environ.pop("WATCH_DATA_KEY"),
                        "APCA-API-SECRET-KEY": os.environ.pop("WATCH_DATA_SECRET")}
        self.client = urllib.request.build_opener(NoRedirect)

    def get(self, path, symbols, **params):
        if not symbols or any(not SYMBOL.fullmatch(sym) for sym in symbols):
            raise ValueError("invalid market symbols")
        query = urllib.parse.urlencode(dict(params, symbols=",".join(sorted(symbols))))
        url = "https://data.alpaca.markets/v2/stocks/" + path + "?" + query
        request = urllib.request.Request(url, headers=self.headers)
        with self.client.open(request, timeout=18) as response:
            data = json.load(response)
        return data

    def bars(self, symbols, start, end, frame):
        args = dict(start=start.isoformat(), end=end.isoformat(), timeframe=frame,
                    adjustment="raw", feed="sip", limit=10000)
        result = {s: [] for s in symbols}
        # SIP can paginate on underlying minute bars before aggregation.
        # 51 symbols x 21 sessions x 1,380 minutes is below 150 full pages.
        seen = set()
        for _ in range(160):
            data = self.get("bars", symbols, **args)
            for sym, rows in data["bars"].items():
                result[sym].extend(rows)
            if not data.get("next_page_token"):
                return result
            if data["next_page_token"] in seen:
                raise ValueError("repeated market cursor")
            seen.add(data["next_page_token"])
            args["page_token"] = data["next_page_token"]
        raise ValueError("incomplete pagination")

    def daily(self, symbols, day, close):
        return self.bars(symbols, datetime.combine(day, time(), ET),
                         datetime.combine(day, close, ET) + timedelta(minutes=1), "1Day")


def daily_row(rows, day):
    if len(rows) != 1 or parse_stamp(rows[0]["t"]) != datetime.combine(day, time(), ET):
        raise ValueError("missing, duplicate or wrong-session SIP daily bar")
    row = rows[0]
    o, h, low, c, volume = [positive(row[k]) for k in ("o", "h", "l", "c", "v")]
    if not low <= min(o, c) <= max(o, c) <= h or not float(volume).is_integer():
        raise ValueError("invalid SIP range or volume")
    return dict(open=o, high=h, low=low, close=c, volume=volume)


def split_bars(rows, calendar):
    """Trade-date OHLCV for disjoint half-hour intervals, excluding closing prints at 16:00."""
    buckets = {}
    last = None
    for row in rows:
        stamp = parse_stamp(row["t"])
        if stamp.minute not in (0, 30) or stamp.second or stamp.microsecond or (last and stamp <= last):
            raise ValueError("duplicate, unordered or unaligned half-hour bar")
        last = stamp
        day, segment = session(stamp, calendar)
        if segment == "closed":
            continue
        o, h, low, c, v = [positive(row[k]) for k in ("o", "h", "l", "c", "v")]
        if not low <= min(o, c) <= max(o, c) <= h or not float(v).is_integer():
            raise ValueError("bad intraday OHLCV")
        group = buckets.setdefault(day.isoformat(), {}).setdefault(
            segment, dict(open=o, high=h, low=low, volume=0, count=0, start=stamp.isoformat()))
        group.update(high=max(group["high"], h), low=min(group["low"], low), close=c,
                     volume=group["volume"] + v, count=group["count"] + 1, last=stamp.isoformat())
    return buckets
