"""Recover an incomplete closing bar from a separate, bounded Yahoo daily request."""
from __future__ import annotations

from datetime import datetime, timezone
import math

import pandas as pd


PRICES = ("Open", "High", "Low", "Close", "Adj Close")
ACTIONS = ("Dividends", "Stock Splits")
FIELDS = (*PRICES, "Volume", *ACTIONS)
ET = "America/New_York"


class CloseRecoveryError(ValueError):
    def __init__(self, reason, observations):
        super().__init__(reason)
        self.observations = observations


class IncompleteClose(CloseRecoveryError):
    """The source has not supplied a complete, usable close."""


class ConflictingClose(CloseRecoveryError):
    """The sources supplied incompatible values; the delayed retry must abstain."""


def _check_known_values(symbol, day, primary, replacement, fields, evidence):
    if primary is None or replacement is None:
        return
    for field in fields:
        left, right = primary[field], replacement[field]
        if left is None or right is None:
            continue
        # The same feed represents actions in identical units. Even zero or a small
        # difference is meaningful. Prices on the overlap retain their existing tolerance.
        agree = left == right if field in ACTIONS else math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-8)
        if not agree:
            evidence["conflict"] = {"session": str(day.date()), "field": field,
                                    "primary_bar": primary, "replacement_bar": replacement}
            raise ConflictingClose(f"{symbol} {day.date()}: conflicting {field}", evidence)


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
        _check_known_values(symbol, day, primary, candidate, ACTIONS, evidence)
        overlap = history.index.intersection(recent.index)
        previous = overlap[(overlap >= start) & (overlap < day)]
        if previous.empty:
            raise ValueError("retry has no earlier common session to verify units")
        check = previous.max()
        complete_reference = False
        for when in previous:
            base, other = _day_row(history, when), _day_row(recent, when)
            fields = (*ACTIONS, *PRICES) if when == check else ACTIONS
            _check_known_values(symbol, when, base, other, fields, evidence)
            if when == check:
                complete_reference = all(base[field] is not None and other[field] is not None for field in fields)
        evidence["overlap_session"] = str(check.date())
        # The price-unit reference session must contain all comparison fields.
        if not complete_reference:
            raise ValueError(f"retry lacks complete comparison fields for overlap session {check.date()}")
        evidence["overlap_verified"] = True
        if not candidate or None in candidate.values() or candidate["Volume"] <= 0 or not candidate["Volume"].is_integer():
            raise ValueError("retry lacks a complete positive-volume daily bar")
        if (min(candidate[k] for k in PRICES) <= 0 or candidate["Low"] > min(candidate["Open"], candidate["Close"])
                or candidate["High"] < max(candidate["Open"], candidate["Close"])
                or min(candidate["Dividends"], candidate["Stock Splits"]) < 0):
            raise ValueError("retry contains invalid prices or corporate actions")
    except ConflictingClose:
        raise
    except Exception as exc:
        raise IncompleteClose(f"{symbol} {day.date()}: {exc}", evidence) from exc
    # The previous history, including all split and dividend events, is left intact.
    repaired = pd.concat([history.loc[history.index != day], recent.loc[[day]]]).sort_index()
    return repaired, evidence
