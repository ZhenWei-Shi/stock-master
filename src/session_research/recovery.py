"""Resolve failed symbols in an isolated side study. Never fill an official forward gap."""
from datetime import datetime, timedelta
import hashlib
import json
import math
import os

import pandas as pd

from ..factor_lab.cache import validate_panel
from ..factor_lab.publication import publish_json
from ..kline_market import _checked_panel, _read_csv, _staged_csv, expected_dates, load_symbols
from ..kline_reviewed_bars import apply_reviewed_bar
from ..kline_rules import RULE_HASH, ScreenPanel, sha256
from .inputs import read, receipt
from .market import ET, UTC, daily_row, parse_stamp, positive


def verified_bar(raw, sip, reference_close):
    """Reject company actions and differences outside the offending daily extreme."""
    if raw["split"] != 0 or raw["dividend"] != 0:
        raise ValueError("company action requires review")
    if raw["high"] < raw["low"]:
        raise ValueError("inverted daily extremes")
    for key in ["open", "close"]:
        value = raw[key] if key == "open" else reference_close
        if not math.isclose(positive(value), sip[key], abs_tol=0.005, rel_tol=0):
            raise ValueError("source disagreement on " + key)
    o, c = sip["open"], sip["close"]
    for key, suspect, edge in (("high", raw["high"] < max(o, c), max(o, c)),
                               ("low", raw["low"] > min(o, c), min(o, c))):
        positive(raw[key])
        expected = edge if suspect else raw[key]
        if not math.isclose(sip[key], expected, abs_tol=0.01, rel_tol=0):
            raise ValueError("unconfirmed " + key)
    if abs(positive(raw["volume"]) / sip["volume"] - 1) > .05:
        raise ValueError("volume discrepancy over 5%")
    return sip


def regular_close(symbol, day, closing):
    from curl_cffi import requests
    response = requests.get("https://query1.finance.yahoo.com/v8/finance/chart/" + symbol,
                            params={"range": "5d", "interval": "1d", "includePrePost": "false"},
                            impersonate="chrome", timeout=15)
    response.raise_for_status()
    meta = response.json()["chart"]["result"][0]["meta"]
    stamp = datetime.fromtimestamp(meta["regularMarketTime"], ET)
    if (meta["symbol"] != symbol or meta["currency"] != "USD"
            or meta["exchangeTimezoneName"] != "America/New_York"
            or abs(stamp - datetime.combine(day, closing, ET)) > timedelta(minutes=5)):
        raise ValueError("unverified Yahoo regular close")
    return positive(meta["regularMarketPrice"]), stamp.isoformat()


def repair_history(frame, symbol, output):
    """Re-use a corroborated past extreme only on an exact unadjusted price basis."""
    fixes = []
    for index, row in frame.iloc[:-1].iterrows():
        if row.high >= max(row.open, row.close) and row.low <= min(row.open, row.close):
            continue
        day = row.date.date()
        path = output / "supplements" / str(day) / "review.json"
        if not path.is_file():
            raise ValueError(f"no reviewed history for {symbol} {day}")
        saved = read(path)
        matches = [x for x in saved["repairs"] if x["symbol"] == symbol and x["date"] == str(day)]
        if (len(matches) != 1 or saved["date"] != str(day)
                or saved["panel_sha256"] != sha256(path.with_name("panel.csv"))
                or (frame.loc[index:, "split"] != 0).any()):
            raise ValueError("unverified or split-adjusted historical row")
        bar = matches[0]["sip_raw_daily"]
        source = _read_csv(path.with_name("panel.csv"))
        old = source[(source.date == row.date) & (source.symbol == symbol)]
        if len(old) != 1 or any(old.iloc[0][k] != bar[k] for k in ("open", "high", "low", "close", "volume")):
            raise ValueError("review differs from frozen historical row")
        verified_bar(row.to_dict(), bar, row.close)
        for field in ("open", "high", "low", "close", "volume"):
            frame.at[index, field] = bar[field]
        fixes.append({"date": str(day), "review_sha256": sha256(path)})
    return fixes


def resolve(symbol, day, start, calendar, market, cache):
    import yfinance as yf
    yf.set_tz_cache_location(str(cache))
    history = yf.Ticker(symbol).history(start=str(start), end=str(day + timedelta(days=1)),
                                        interval="1d", prepost=False, actions=True, auto_adjust=False,
                                        repair=False, timeout=18, raise_errors=True)
    if (history.empty or str(history.index.tz) != "America/New_York" or not history.index.is_unique
            or not history.index.equals(history.index.normalize()) or history.index[-1].date() != day):
        raise ValueError("missing or ambiguous Yahoo dates")
    names = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
             "Adj Close": "adj_close", "Volume": "volume", "Dividends": "dividend", "Stock Splits": "split"}
    frame = history[list(names)].rename(columns=names).reset_index(drop=True)
    frame.insert(0, "date", history.index.tz_localize(None))
    frame.insert(1, "symbol", symbol)
    reviewed = apply_reviewed_bar(symbol, frame)
    past = repair_history(frame, symbol, cache.parent)
    closing = calendar[day][1]
    raw = {k: float(frame.at[len(frame)-1, k]) for k in names.values()}
    sip = daily_row(market.daily({symbol}, day, closing)[symbol], day)
    price = raw["close"]
    reference_time = None
    if pd.isna(price):
        price, reference_time = regular_close(symbol, day, closing)
    result = verified_bar(raw, sip, price)
    if not pd.isna(raw["adj_close"]) and not math.isclose(raw["adj_close"], price, abs_tol=.005):
        raise ValueError("adjustment basis mismatch")
    if pd.isna(raw["adj_close"]) and day != datetime.now(ET).date():
        raise ValueError("missing historical adjustment")
    # On the current ex-action-free day the unadjusted and adjusted closes agree.
    for key, value in dict(result, adj_close=result["close"]).items():
        frame.at[len(frame)-1, key] = value
    evidence = {"symbol": symbol, "date": str(day), "sip_raw_daily": sip,
                "yahoo": {k: v if math.isfinite(v) else None for k, v in raw.items()},
                "regular_close_check": price, "regular_time": reference_time, "reviewed": reviewed,
                "observed_at": datetime.now(UTC).isoformat(), "history_repairs": past}
    return validate_panel(frame), evidence


def recoverable_failure(failure, day):
    """Admit a failed SIP lookup, never a rejected independent price check."""
    if failure.get("type") in ("CacheError", "IncompleteClose"):
        return True
    obs = failure.get("observations")
    return (failure.get("type") == "ValueError" and isinstance(obs, dict)
            and obs.get("stage") == "sip_read" and obs.get("bar_date") == str(day)
            and failure.get("message") in ("SIP HTTP 401", "SIP HTTP 403",
                                           "SIP access or transport unavailable")
            and all(type(obs.get(k)) is bool for k in ("missing_close", "bad_high", "bad_low"))
            and sum(obs[k] for k in ("missing_close", "bad_high", "bad_low")) == 1)


def reconstruct(local, day, calendar, market, output):
    key = str(day)
    root = local / "kline-v1/forward"
    original = root / "ledger/signals" / (key + ".json")
    destination = output / "supplements" / key
    result_path = destination / "review.json"
    if original.exists():
        return {"status": "official_available", "date": key}
    if result_path.exists():
        saved = read(result_path)
        if (saved["date"] != key or saved["panel_sha256"] != sha256(destination / "panel.csv")
                or saved["rules_sha256"] != RULE_HASH or saved["status"] != "supplement_only"
                or saved["failure_sha256"] != sha256(local / "stock-windows" / key / "audit_close/kline-failures.json")):
            raise ValueError("existing supplement mismatch")
        frame = _read_csv(destination / "panel.csv")
        symbols = load_symbols()
        _checked_panel(frame, (*symbols, "SPY"), expected_dates(day)[1])
        panel = ScreenPanel(frame, symbols)
        if panel.freeze(len(panel.dates)-1)["groups"] != saved["groups"]:
            raise ValueError("supplement groups mismatch")
        return saved
    rec = receipt(local, day)
    step = rec["steps"]["kline"]
    folder = local / "stock-windows" / key / "audit_close"
    failure = folder / "kline-failures.json"
    if (step["state"] != "failed" or step["returncode"] != 2
            or step.get("source_failures_sha256") != sha256(failure)
            or step["output_sha256"] != sha256(folder / "kline.out")):
        raise ValueError("missing verified market-stage failure")
    last = json.loads((folder / "kline.out").read_text(encoding="utf-8-sig").splitlines()[-1])
    if last["as_of"] != key or last["stage"] != "market" or last["status"] != "incomplete":
        raise ValueError("not a failed acquisition")
    failed = read(failure)["failures"]
    missing = {f["symbol"] for f in failed}
    symbols = load_symbols()
    pool = (*symbols, "SPY")
    if (not 1 <= len(failed) <= 3 or len(missing) != len(failed) or not missing.issubset(pool)
            or not all(recoverable_failure(f, day) for f in failed)):
        raise ValueError("unexpected failure scope")
    staging = root / "market" / key / "staging"
    start, sessions = expected_dates(day)
    binding = read(staging / "request.json")
    request = {"symbols": list(pool), "start": str(start), "end": str(day + timedelta(days=1))}
    if (binding["request"] != request
            or binding["fingerprint"] != hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()):
        raise ValueError("changed request")
    parts, repairs, sources = [], [], {}
    for sym in pool:
        if sym in missing:
            frame, evidence = resolve(sym, day, start, calendar, market, output / "cache")
            repairs.append(evidence)
        else:
            path = staging / (sym + ".csv")
            meta = read(path.with_suffix(".json"))
            observed = parse_stamp(meta["retrieved_at_utc"])
            if (meta["symbol"] != sym or sha256(path) != meta["sha256"]
                    or not datetime.combine(day, calendar[day][1], ET) < observed <= parse_stamp(step["ended_utc"])):
                raise ValueError("invalid frozen source " + sym)
            sources[sym] = meta["sha256"]
            frame = _read_csv(path)
        if set(frame.symbol) != {sym} or list(frame.date.dt.date) != sessions or (frame.volume <= 0).any():
            raise ValueError("incomplete or unexpected symbol " + sym)
        parts.append(frame)
    frame, _ = _checked_panel(pd.concat(parts, ignore_index=True), pool, sessions)
    panel = ScreenPanel(frame, symbols)
    signal = panel.freeze(len(panel.dates)-1)
    if len(signal["groups"]["eligible"]) != len(symbols):
        raise ValueError("incomplete universe")
    destination.mkdir(exist_ok=True, parents=True)
    csv = destination / "panel.csv"
    with _staged_csv(frame, destination) as temporary:
        if not csv.exists():
            os.link(temporary, csv)
        if sha256(csv) != sha256(temporary):
            raise ValueError("conflicting supplement")
    report = dict(status="supplement_only", date=key, rows=len(frame), panel_sha256=sha256(csv),
                  rules_sha256=RULE_HASH, groups=signal["groups"], repairs=repairs, sources=sources,
                  recorded_utc=datetime.now(UTC).isoformat(), failure_sha256=sha256(failure),
                  volume_basis="provider daily volume, SIP full bar on repaired rows; not core-only")
    publish_json(result_path, report)
    return report
