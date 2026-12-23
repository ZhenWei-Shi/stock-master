"""A missing NYSE session is not an incomplete current close."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import time

import pandas as pd

from .factor_lab.cache import REQUIRED_COLUMNS, validate_panel
from .factor_lab.publication import replace_json
from .kline_close_bar import ET, FIELDS, PRICES


def _recent(symbol, days):
    import yfinance as yf

    return yf.Ticker(symbol).history(
        start=str(days[0]), end=str(days[-1] + timedelta(days=1)), interval="1d",
        prepost=False, auto_adjust=False, actions=True, repair=False, timeout=5, raise_errors=True)


def _verified_row(symbol, primary, days, fresh):
    expected = pd.DatetimeIndex(days, tz=ET)
    if (not isinstance(fresh, pd.DataFrame) or not isinstance(fresh.index, pd.DatetimeIndex)
            or str(fresh.index.tz) != ET or not fresh.index.equals(expected)
            or not fresh.columns.is_unique or not set(FIELDS).issubset(fresh)):
        raise ValueError("incomplete or ambiguous short-window response")
    part = fresh[list(FIELDS)].copy()
    part.columns = REQUIRED_COLUMNS[2:]
    part.insert(0, "date", fresh.index.tz_localize(None))
    part.insert(1, "symbol", symbol)
    rows = validate_panel(part.reset_index(drop=True))
    if (rows.volume <= 0).any() or (rows.volume % 1 != 0).any():
        raise ValueError("invalid short-window volume")
    if (rows.dividend != 0).any() or (rows.split != 0).any():
        raise ValueError("corporate action in recovery window requires review")
    # The missing session is always the second row. Check both sides, including
    # the current close and every intervening session, before accepting it.
    left = primary.set_index("date")
    for index, row in rows.iterrows():
        if index == 1:
            continue
        anchor = left.loc[row.date]
        for field, name in zip(FIELDS, REQUIRED_COLUMNS[2:]):
            same = (math.isclose(anchor[name], row[name], rel_tol=1e-6, abs_tol=1e-8)
                    if field in PRICES else anchor[name] == row[name])
            if not same:
                raise ValueError(f"{row.date.date()} conflicting {field}")
    evidence = rows.assign(date=rows.date.dt.strftime("%Y-%m-%d")).to_dict("records")
    return rows.iloc[[1]], evidence


def recover_session(frame, symbols, sessions, staging, deadline):
    """Only a single shared recent hole may use a fresh, independently bounded query.

    No previous panel or other ledger is a data source. Return either the complete
    verified pool or a structured acquisition failure, never a partial replacement.
    """
    expected = set(sessions)
    grouped = {s: rows for s, rows in frame.groupby("symbol")}
    missing = {s: sorted(expected - set(rows.date.dt.date)) for s, rows in grouped.items()}
    gaps = missing["SPY"]
    if not gaps or sessions[-1] in gaps:
        return frame, {}
    detail = {s: {"session": str(sessions[-1]), "missing_sessions": list(map(str, gap)),
                  "verification": "not_attempted"} for s, gap in missing.items() if gap}

    def stop(reason):
        failures = [{"symbol": s, "type": "HistoricalSessionGap", "observations": item,
                     "message": f"{s} missing {','.join(item['missing_sessions'])}: {reason}"}
                    for s, item in detail.items()]
        replace_json(staging / "failures.json", {"failures": failures})
        raise RuntimeError(f"SPY missing {','.join(map(str, gaps))}: {reason}\n"
                           f"{len(failures)} requested symbols failed; no complete cache published")

    if (len(gaps) != 1 or gaps[0] not in sessions[-6:-1] or gaps[0] == sessions[0]
            or set(grouped) != set(symbols) or any(g != gaps for g in missing.values())
            or len(frame) != len(symbols)*(len(sessions)-1)
            or (frame.volume <= 0).any() or (frame.volume % 1 != 0).any()):
        stop("not a single common recent gap with valid remaining sessions")
    days = sessions[sessions.index(gaps[0])-1:]
    additions = []
    for s in sorted(symbols, key=lambda s: s != "SPY"):
        if time.monotonic() + 5 >= deadline:
            stop("short-window time budget exhausted")
        try:
            fresh = _recent(s, days)
        except Exception as exc:
            # Network exceptions can contain query strings or other private details.
            detail[s]["verification"] = "fetch_failed"
            stop(f"{s} short-window retrieval failed ({type(exc).__name__})")
        try:
            addition, observed = _verified_row(s, grouped[s], days, fresh)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            detail[s]["verification"] = "rejected"
            stop(f"{s} {str(exc)[:200]}")
        detail[s].update(verification="verified", retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                         source="Yahoo Finance via yfinance", interval="1d", observed=observed)
        additions.append(addition)
    return pd.concat([frame, *additions], ignore_index=True), detail
