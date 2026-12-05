"""Recover an incomplete closing bar from a separate, bounded Yahoo daily request."""
from __future__ import annotations

from datetime import datetime, timezone
import math

import pandas as pd


FIELDS = ("Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits")
ET = "America/New_York"


class IncompleteClose(ValueError):
    def __init__(self, reason, observations):
        super().__init__(reason)
        self.observations = observations


def _day_row(frame, day):
    if not isinstance(frame.index, pd.DatetimeIndex) or str(frame.index.tz) != ET:
        raise ValueError("Yahoo daily history has an unexpected exchange timezone")
    if not frame.index.is_unique or not frame.index.equals(frame.index.normalize()):
        raise ValueError("Yahoo daily history contains duplicate or non-midnight session dates")
    missing = set(FIELDS) - set(frame)
    if missing:
        raise ValueError(f"Yahoo daily response lacks fields: {sorted(missing)}")
    if day not in frame.index:
        return None
    return {name: float(frame.at[day, name]) if pd.notna(frame.at[day, name]) and
            math.isfinite(float(frame.at[day, name])) else None for name in FIELDS}


def prepare_close(symbol, history, request):
    """Leave complete histories alone. Replace only the exact current session, as one row."""
    end = pd.Timestamp(request["end"], tz=ET)
    day = end - pd.DateOffset(days=1)
    primary = _day_row(history, day)
    if primary and None not in primary.values() and primary["Volume"] > 0:
        return history, None

    import yfinance as yf

    start = day - pd.DateOffset(days=10)
    evidence = {"session": str(day.date()), "primary_bar": primary, "source": "Yahoo Finance via yfinance",
                "interval": "1d", "start": str(start.date()), "end_exclusive": request["end"]}
    try:
        recent = yf.Ticker(symbol).history(start=str(start.date()), end=request["end"], auto_adjust=False,
                                           actions=True, repair=False, interval="1d", timeout=20, raise_errors=True)
        candidate = _day_row(recent, day)
        evidence.update(retrieved_at_utc=datetime.now(timezone.utc).isoformat(), replacement_bar=candidate)
        if not candidate or None in candidate.values() or candidate["Volume"] <= 0 or not candidate["Volume"].is_integer():
            raise ValueError("retry lacks a complete positive-volume daily bar")
        if (min(candidate[k] for k in FIELDS[:5]) <= 0 or candidate["Low"] > min(candidate["Open"], candidate["Close"])
                or candidate["High"] < max(candidate["Open"], candidate["Close"])
                or min(candidate["Dividends"], candidate["Stock Splits"]) < 0):
            raise ValueError("retry contains invalid prices or corporate actions")
        overlap = history.index.intersection(recent.index)
        previous = overlap[(overlap >= start) & (overlap < day)]
        if previous.empty:
            raise ValueError("retry has no earlier common session to verify units")
        check = previous.max()
        base, other = _day_row(history, check), _day_row(recent, check)
        # Volume can be revised by the provider. Compare price units and corporate actions instead.
        for field in (f for f in FIELDS if f != "Volume"):
            if base[field] is None or other[field] is None or not math.isclose(
                    base[field], other[field], rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(f"retry disagrees on {field} for overlap session {check.date()}")
        evidence["overlap_session"] = str(check.date())
    except Exception as exc:
        raise IncompleteClose(f"{symbol} {day.date()}: {exc}", evidence) from exc
    # The previous history, including all split and dividend events, is left intact.
    repaired = pd.concat([history.loc[history.index != day], recent.loc[[day]]]).sort_index()
    return repaired, evidence
