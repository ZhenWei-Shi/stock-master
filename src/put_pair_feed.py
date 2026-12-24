"""Read-only Alpaca indicative option quotes and Yahoo underlying prices."""
import math
import os
from datetime import datetime, timedelta

import requests

from .options_auto import DTE_MIN, DTE_MAX, SCAN_UNIVERSE, parse_occ


def timestamp(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.utcoffset() is None:
        raise ValueError("timestamp missing timezone")
    return stamp


class Feed:
    def __init__(self):
        self.http = requests.Session()
        self.http.headers.update({
            "APCA-API-KEY-ID": os.environ["SIM_DATA_KEY"],
            "APCA-API-SECRET-KEY": os.environ["SIM_DATA_SECRET"],
        })

    def _get(self, url, params=None):
        res = self.http.get(url, params=params, timeout=(5, 12), allow_redirects=False)
        if res.status_code != 200:
            raise RuntimeError(f"market data GET returned {res.status_code}")
        return res.json()

    def clock(self):
        return self._get("https://paper-api.alpaca.markets/v2/clock")

    def calendar(self, day):
        return self._get("https://paper-api.alpaca.markets/v2/calendar",
                         {"start": day.isoformat(), "end": day.isoformat()})

    def _snapshots(self, suffix, params):
        out = {}
        params = dict(params, feed="indicative", limit=1000)
        for _ in range(12):
            data = self._get("https://data.alpaca.markets/v1beta1/options/snapshots" + suffix, params)
            page = data["snapshots"]
            if not isinstance(page, dict) or out.keys() & page.keys():
                raise ValueError("invalid or overlapping snapshot page")
            out.update(page)
            if not data.get("next_page_token"):
                return out
            params["page_token"] = data["next_page_token"]
        raise ValueError("incomplete snapshot pagination")

    def chain(self, symbol, spot, day):
        return self._snapshots("/" + symbol, {
            "type": "put", "expiration_date_gte": str(day + timedelta(days=DTE_MIN)),
            "expiration_date_lte": str(day + timedelta(days=DTE_MAX)),
            "strike_price_gte": round(spot * .85, 2), "strike_price_lte": round(spot * 1.02, 2),
        })

    def quotes(self, symbols):
        return self._snapshots("", {"symbols": ",".join(sorted(symbols))}) if symbols else {}


def quote_row(symbol, snap, now):
    """Only positive, coherent and recent two-sided quotes are executable."""
    q = snap.get("latestQuote") or {}
    if not q.get("t"):
        return None
    try:
        age = (now - timestamp(q["t"])).total_seconds()
        bid, ask = float(q.get("bp") or 0), float(q.get("ap") or 0)
        bs, ask_size = int(q.get("bs") or 0), int(q.get("as") or 0)
    except (ValueError, TypeError, OverflowError, AttributeError):
        return None
    if not (0 <= age <= 90 and 0 < bid <= ask and math.isfinite(ask)):
        return None
    root, expiry, kind, strike = parse_occ(symbol)
    if kind != "P" or root not in SCAN_UNIVERSE:
        raise ValueError("unexpected option contract")
    iv = snap.get("impliedVolatility")
    delta = (snap.get("greeks") or {}).get("delta")
    return {"symbol": symbol, "expiry": expiry, "strike": strike, "bid": bid, "ask": ask,
            "bs": bs, "as": ask_size, "at": q["t"],
            "iv": iv if isinstance(iv, (float, int)) and math.isfinite(iv) and iv > 0 else None,
            "delta": delta if isinstance(delta, (float, int)) and -1 <= delta <= 0 else None}


def underlying_panel(day):
    import numpy as np
    import yfinance as yf

    symbols = [*SCAN_UNIVERSE, "^VIX"]
    panel = yf.download(symbols, period="3mo", interval="1d", auto_adjust=True,
                        progress=False, threads=True, timeout=10)["Close"]
    values = {}
    for symbol in symbols:
        series = panel[symbol].dropna()
        if len(series) < 21 or series.index[-1].date() != day:
            raise ValueError(f"{symbol}: missing same-session underlying bars")
        levels = series.iloc[-21:].to_numpy(dtype=float)
        if not np.isfinite(levels).all() or min(levels) <= 0:
            raise ValueError(f"{symbol}: invalid underlying prices")
        rv = float(np.diff(np.log(levels)).std(ddof=1) * np.sqrt(252))
        values[symbol] = (round(float(levels[-1]), 2), round(rv, 4))
    return values
