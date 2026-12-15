"""Read-only market data for the separate, indicative earnings study.

https://docs.alpaca.markets/us/docs/historical-option-data
https://docs.alpaca.markets/us/reference/get-options-contracts
The quotes are indicative derivatives. They are not historical OPRA bids or offers.
"""
import math
import os
import re
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import requests


ET = ZoneInfo("America/New_York")
PAPER = "https://paper-api.alpaca.markets/v2/"
DATA = "https://data.alpaca.markets/"
SYMBOL = re.compile(r"[A-Z]{1,6}")
SOURCE = "alpaca-indicative-iex-v1"


class Unavailable(ValueError):
    """Only fixed diagnostics, never request headers or the response body."""


def stamp(value):
    # Python 3.10 fromisoformat requires 3 or 6 fractional digits.
    text = re.sub(r"\.(\d+)", lambda m: "." + m[1][:6].ljust(6, "0"), value.replace("Z", "+00:00"))
    dt = datetime.fromisoformat(text)
    if dt.utcoffset() is None:
        raise Unavailable("missing_timezone")
    return dt.astimezone(ET)


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise Unavailable("invalid_market_value")
    return value


def validate_times(times, observed):
    if observed.utcoffset() is None:
        raise Unavailable("missing_timezone")
    if any(not timedelta(0) <= observed - t <= timedelta(seconds=120) for t in times):
        raise Unavailable("stale_or_future")
    if max(times) - min(times) > timedelta(seconds=60):
        raise Unavailable("quote_skew")


def in_window(now, day):
    local = now.astimezone(ET)
    return now.utcoffset() is not None and local.date() == day and time(15, 50) <= local.time() < time(15, 55)


def select_pair(rows, symbol, spot, earliest):
    """Select by listing before observing prices. Do not substitute a more liquid strike."""
    groups = {}
    for row in rows:
        if (row["root_symbol"] != symbol or row["underlying_symbol"] != symbol
                or row["status"] != "active" or row["tradable"] is not True or str(row["size"]) != "100"):
            continue
        expiry = date.fromisoformat(row["expiration_date"])
        strike = positive(float(row["strike_price"]))
        if expiry < earliest:
            continue
        side = row["type"]
        cp = {"call": "C", "put": "P"}[side]
        name = f"{symbol}{expiry:%y%m%d}{cp}{round(strike * 1000):08d}"
        if row["symbol"] != name:
            continue  # adjusted or alternate roots
        pair = groups.setdefault((expiry, strike), {})
        if side in pair:
            raise Unavailable("duplicate_contract")
        pair[side] = name
    keys = [k for k, pair in groups.items() if len(pair) == 2]
    if not keys:
        raise Unavailable("no_standard_pair")
    chosen = min(keys, key=lambda k: (k[0], abs(k[1] - spot), k[1]))
    return dict(expiry=str(chosen[0]), strike=chosen[1], **groups[chosen])


def parse_pair(snapshots, contract, spot):
    item = {"spot": spot["price"], "contract": contract}
    for side in ("call", "put"):
        snap = snapshots.get(contract[side]) or {}
        quote = snap.get("latestQuote")
        if not quote:
            raise Unavailable("missing_" + side)
        bid, ask = positive(quote["bp"]), positive(quote["ap"])
        if bid > ask:
            raise Unavailable("crossed_" + side)
        item[side + "_bid"] = bid
        item[side + "_ask"] = ask
        item[side + "_time"] = stamp(quote["t"]).isoformat()
        item[side + "_sizes"] = [positive(quote["bs"]), positive(quote["as"])]
        iv = snap.get("impliedVolatility")
        item[side + "_iv"] = iv if type(iv) in (int, float) and math.isfinite(iv) and iv > 0 else None
    item["bid"] = item["call_bid"] + item["put_bid"]
    item["ask"] = item["call_ask"] + item["put_ask"]
    item["mid"] = (item["bid"] + item["ask"]) / 2
    return item


def check_pair(item, spot, observed):
    validate_times([stamp(spot["time"]), stamp(item["call_time"]), stamp(item["put_time"])], observed)


class Reader:
    def __init__(self):
        key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
        if not key or not secret:
            raise Unavailable("no_existing_entitlement")
        self.headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}

    def _get(self, url, **params):
        try:
            reply = requests.get(url, headers=self.headers, params=params,
                                 timeout=(3, 7), allow_redirects=False)
            if reply.status_code != 200:
                raise Unavailable(f"HTTP_{reply.status_code}")
            return reply.json()
        except requests.RequestException as exc:
            raise Unavailable(type(exc).__name__) from None

    def check_clock(self, day):
        clock = self._get(PAPER + "clock")
        now = datetime.now(ET)
        at, close = stamp(clock["timestamp"]), stamp(clock["next_close"])
        if (clock["is_open"] is not True or not in_window(at, day) or not in_window(now, day)
                or close.date() != day or now >= close or abs(now - at) > timedelta(seconds=60)):
            raise Unavailable("closed_or_wrong_clock")

    def spot(self, symbol):
        if not SYMBOL.fullmatch(symbol):
            raise Unavailable("unsupported_symbol")
        item = self._get(DATA + "v2/stocks/trades/latest", symbols=symbol, feed="iex")["trades"].get(symbol)
        if not item:
            raise Unavailable("no_stock_trade")
        return dict(price=positive(item["p"]), time=stamp(item["t"]).isoformat())

    def select(self, symbol, spot, earliest):
        # Explicit bounds avoid the API's default cutoff of this weekend.
        params = dict(underlying_symbols=symbol, root_symbol=symbol, status="active",
                      expiration_date_gte=str(earliest), expiration_date_lte=str(earliest + timedelta(days=38)),
                      limit=10000)
        rows, pages = [], set()
        for _ in range(5):
            data = self._get(PAPER + "options/contracts", **params)
            rows.extend(data["option_contracts"])
            token = data.get("next_page_token")
            if not token:
                return select_pair(rows, symbol, spot["price"], earliest)
            if token in pages:
                raise Unavailable("duplicate_page")
            pages.add(token)
            params["page_token"] = token
        raise Unavailable("incomplete_contracts")

    def quote(self, contract, spot):
        names = [contract["call"], contract["put"]]
        data = self._get(DATA + "v1beta1/options/snapshots", symbols=",".join(names), feed="indicative")
        return parse_pair(data["snapshots"], contract, spot)


def diagnostics(reader, symbol, earliest):
    """Transport and validation check only. Never publish to a study."""
    spot = reader.spot(symbol)
    contract = reader.select(symbol, spot, earliest)
    pair = reader.quote(contract, spot)
    now = datetime.now(ET)
    issue = None
    try:
        check_pair(pair, spot, now)
    except Unavailable as exc:
        issue = str(exc)
    return dict(mode="probe_only", recorded=False, source=SOURCE, symbol=symbol, observed=now.isoformat(),
                stock_time=spot["time"], option=pair, freshness_error=issue, in_window=in_window(now, now.date()))


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description="Non-recording transport probe for one options pair.")
    parser.add_argument("symbol")
    parser.add_argument("earliest", type=date.fromisoformat)
    args = parser.parse_args()
    print(json.dumps(diagnostics(Reader(), args.symbol, args.earliest), allow_nan=False))
