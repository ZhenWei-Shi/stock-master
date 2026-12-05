"""Freeze a complete, immutable one-year daily-bar input for a post-close screen."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time as clock
from zoneinfo import ZoneInfo

import pandas as pd

from .event_lab import sessions_between
from .factor_lab.__main__ import load_config
from .factor_lab.cache import REQUIRED_COLUMNS, validate_panel
from .factor_lab.download import fetch_panel
from .factor_lab.publication import publish_json, replace_json
from .kline_close_bar import prepare_close

BENCHMARK = "SPY"
REGISTRATION = Path(__file__).resolve().parents[1] / "research" / "factor_lab_v1.toml"
ET = ZoneInfo("America/New_York")
CALENDAR_URL = "https://www.nyse.com/trade/hours-calendars"
ADJUSTMENT_URL = "https://help.yahoo.com/kb/SLN28256.html"
# NYSE published early closes for this prospective registration. Outside published
# years a conservative 16:00 gate also permits collecting after any early close.
EARLY_CLOSES = {date.fromisoformat(d) for d in (
    "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24",
    "2027-11-26", "2028-07-03", "2028-11-24")}
# Single reviewed issuer observation. Never read a later quote for this date.
V_SESSION = date(2026, 11, 30)
V_ISSUER_QUOTE = {"symbol": "V", "currency": "USD", "session_end": "2026-11-30T16:00:00-05:00",
                  "observed_utc": "2026-12-01T00:37:53+00:00", "open": 431.00, "high": 431.00,
                  "low": 425.81, "close": 428.75, "volume": 13703144,
                  "url": "https://investor.visa.com/stock-information/quote-chart/default.aspx"}


def load_symbols() -> tuple[str, ...]:
    """The 50 registered equities in deterministic order, excluding SPY."""
    config, _ = load_config(REGISTRATION)
    if config["benchmark"] != BENCHMARK or len(config["symbols"]) != 50:
        raise ValueError("The registered 50-stock and SPY universe changed")
    return tuple(sorted(config["symbols"]))


def expected_dates(as_of: date) -> tuple[date, list[date]]:
    start = (pd.Timestamp(as_of) - pd.DateOffset(years=1)).date() + timedelta(days=1)
    sessions = set(sessions_between(start, as_of))
    # NYSE does not move a Saturday New Year's holiday to Dec 31.
    for year in range(start.year, as_of.year + 1):
        dec31 = date(year, 12, 31)
        if start <= dec31 <= as_of and dec31.weekday() == 4:
            sessions.add(dec31)
    sessions.discard(date(2025, 1, 9))  # President Carter national day of mourning
    return start, sorted(sessions)


def closed_session(as_of: date, sessions: list[date], now: datetime) -> datetime:
    if not sessions or sessions[-1] != as_of:
        raise ValueError(f"{as_of} is not an NYSE session")
    close = datetime.combine(as_of, time(13 if as_of in EARLY_CLOSES else 16), ET)
    if now.tzinfo is None or now <= close:
        raise ValueError(f"{as_of} has not finished its New York regular session")
    return close


@contextmanager
def _archive_lock(path: Path, wait_seconds: float = 180):
    """Lock the same permanent inode throughout fetch, verification and commit."""
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        deadline = clock.monotonic() + wait_seconds
        while True:
            handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if clock.monotonic() >= deadline:
                    raise TimeoutError("Another process is collecting this market archive") from exc
                clock.sleep(0.2)
        yield  # Closing the handle releases the OS lock, including after process death.


def _checked_panel(frame, symbols, sessions):
    checked = validate_panel(frame)
    if set(checked["symbol"]) != set(symbols) or len(sessions) < 120:
        raise ValueError("The complete registered universe and at least 120 sessions are required")
    by_symbol = {}
    expected = set(sessions)
    for symbol, rows in checked.groupby("symbol", sort=True):
        observed = set(rows.date.dt.date)
        gaps = sorted(expected - observed)
        if observed - expected or sessions[-1] not in observed:
            raise ValueError(f"{symbol} has off-calendar rows or is missing the requested closing bar")
        zero_volume = list(rows.loc[rows.volume == 0, "date"].dt.strftime("%Y-%m-%d"))
        if symbol == BENCHMARK and (gaps or zero_volume):
            raise ValueError("SPY requires a complete positive-volume NYSE calendar")
        if (rows.volume % 1 != 0).any():
            raise ValueError(f"{symbol} contains fractional volume")
        by_symbol[symbol] = {"rows": len(rows), "dividend_events": int((rows.dividend > 0).sum()),
                             "missing_sessions": [str(day) for day in gaps], "zero_volume": zero_volume,
                             "split_events": {r.date.date().isoformat(): r.split
                                              for r in rows[rows.split > 0].itertuples()}}
    return checked, by_symbol


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def _staged_csv(panel, directory):
    # Create the file directly in its destination directory so its NTFS ACL
    # is inherited from the archive, even when the collector runs as another user.
    fd, filename = tempfile.mkstemp(prefix=".panel-", suffix=".tmp", dir=directory)
    path = Path(filename)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            panel.to_csv(stream, index=False, date_format="%Y-%m-%d", float_format="%.17g", lineterminator="\n")
            stream.flush()
            os.fsync(stream.fileno())
        yield path
    finally:
        path.unlink(missing_ok=True)


def _read_csv(path):
    frame = pd.read_csv(path, parse_dates=["date"], dtype={"symbol": str}, float_precision="round_trip")
    if tuple(frame.columns) != tuple(REQUIRED_COLUMNS):
        raise ValueError(f"Unexpected columns in {path.name}")
    return frame


def _reviewed_visa_bar(history):
    """Replace only the reviewed bad bar; a valid or different provider revision is never edited."""
    cols = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close",
            "Volume": "volume", "Dividends": "dividend", "Stock Splits": "split"}
    if history.index.tz is None or str(history.index.tz) != "America/New_York":
        raise ValueError("Unrecognized Visa source timezone")
    part = history[list(cols)].rename(columns=cols).copy()
    part.insert(0, "date", history.index.tz_localize(None).normalize())
    part.insert(1, "symbol", "V")
    part.reset_index(drop=True, inplace=True)
    selected = part.index[part.date == pd.Timestamp(V_SESSION)]
    if len(selected) != 1:
        raise ValueError("The reviewed Visa session is missing or duplicated")
    i = selected[0]
    raw = {key: float(part.at[i, key]) for key in cols.values()}
    if raw["open"] <= raw["high"]:
        # The source has since published a potentially valid bar. Validate the full history.
        return validate_panel(part), None
    # A later cash dividend can change only adjusted close. A subsequent split
    # changes all the OHLC and volume units; such a version needs separate review.
    if ((part.loc[part.date > pd.Timestamp(V_SESSION), "split"] != 0).any()
            or raw["split"] or raw["dividend"]
            or not all(math.isclose(raw[key], expected, rel_tol=0, abs_tol=0.0001)
                       for key, expected in {"open": 431., "high": 430.91, "low": 425.81, "close": 428.75}.items())):
        raise ValueError("Visa price units, actions or error signature changed; a new source review is required")
    for key in ("open", "high", "low", "close", "volume"):
        part.at[i, key] = V_ISSUER_QUOTE[key]
    return validate_panel(part), {"session": str(V_SESSION), "issuer_regular_session_ohlcv": V_ISSUER_QUOTE,
                                 "rejected_yahoo_row": raw, "retained_yahoo_fields": ["adj_close", "dividend", "split"],
                                 "reason": "Yahoo open exceeded reported high; issuer entire OHLCV used at close. "
                                           "Issuer volume is as observed and can be revised."}


def _fetch(config, staging):
    options = {"prepare_history": prepare_close,
               "required_session": pd.Timestamp(config["download_end_exclusive"]) - pd.Timedelta(days=1)}
    try:
        return fetch_panel(config, staging, **options)
    except RuntimeError:
        failure_file = staging / "failures.json"
        if not failure_file.is_file():
            raise
        failures = json.loads(failure_file.read_bytes())["failures"]
        if (len(failures) != 1 or failures[0]["symbol"] != "V"
                or "inconsistent OHLC range" not in failures[0]["message"]
                or str(V_SESSION) not in failures[0]["message"]):
            raise
    import yfinance as yf
    history = yf.Ticker("V").history(start=config["download_start"], end=config["download_end_exclusive"],
                                     auto_adjust=False, actions=True, repair=False, interval="1d",
                                     timeout=20, raise_errors=True)
    history, recovery = prepare_close("V", history, {"end": config["download_end_exclusive"]})
    panel, override = _reviewed_visa_bar(history)
    csv_path = staging / "V.csv"
    with _staged_csv(panel, staging) as tmp:
        os.replace(tmp, csv_path)
    meta = {"symbol": "V", "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": _sha(csv_path), "rows": len(panel)}
    if override is not None:
        meta["source_override"] = override
    if recovery is not None:
        meta["daily_bar_recovery"] = recovery
    replace_json(staging / "V.json", meta)
    return fetch_panel(config, staging, **options)


def _verify(out, as_of, symbols, sessions):
    meta = json.loads((out / "provenance.json").read_bytes())
    panel_path = out / "panel.csv"
    if (meta.get("schema_version") != 1 or meta.get("as_of_session") != str(as_of)
            or meta.get("panel_sha256") != _sha(panel_path) or meta.get("benchmark") != BENCHMARK
            or meta.get("equities") != list(symbols[:-1])):
        raise ValueError("Frozen market archive failed date, universe, schema or SHA256 verification")
    frame, coverage = _checked_panel(_read_csv(panel_path), symbols, sessions)
    if (meta.get("per_symbol") != coverage or meta.get("expected_sessions") != len(sessions)
            or meta.get("rows") != len(frame) or meta.get("symbols") != len(symbols)):
        raise ValueError("Frozen market archive coverage disagrees with the panel")
    finished = datetime.fromisoformat(meta["completed_utc"])
    close = closed_session(as_of, sessions, finished)
    if meta.get("bar_close_et") != close.isoformat() or not meta.get("provider"):
        raise ValueError("Frozen market archive has an invalid session or provider receipt")
    _check_acquisition(meta["acquisition"], coverage, close, finished)
    return meta


def _check_acquisition(acquired, coverage, close, finished):
    if set(acquired) != set(coverage):
        raise ValueError("Source receipts do not cover the complete registered universe")
    for symbol, item in acquired.items():
        stamp = datetime.fromisoformat(item["retrieved_at_utc"])
        if (item.get("symbol") != symbol or not re.fullmatch(r"[0-9a-f]{64}", item.get("sha256", ""))
                or item.get("rows") != coverage[symbol]["rows"] or stamp.tzinfo is None
                or not close < stamp <= finished or stamp.astimezone(ET).date() != close.date()):
            raise ValueError(f"Invalid source receipt or acquisition time: {symbol}")


def freeze(as_of: date, out: Path, *, now: datetime | None = None) -> dict:
    observed = datetime.now(timezone.utc) if now is None else now
    start, sessions = expected_dates(as_of)
    close = closed_session(as_of, sessions, observed)
    equities = load_symbols()
    symbols = (*equities, BENCHMARK)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with _archive_lock(out / ".market.lock"):
        if (out / "provenance.json").exists():
            return _verify(out, as_of, symbols, sessions)
        if observed.astimezone(ET).date() != as_of:
            raise ValueError("A new prospective market archive requires today's New York session")
        config = {"symbols": list(equities), "benchmark": BENCHMARK, "download_start": str(start),
                  "download_end_exclusive": str(as_of + timedelta(days=1)), "status": "registered 50 stocks plus SPY",
                  "limitations": "Free public daily prices at retrieval time, subject to later revisions"}
        staging = out / "staging"
        _, source = _fetch(config, staging)
        # Re-read the verified staging bytes for bit-identical first and recovery output.
        parts = []
        for symbol in symbols:
            path = staging / f"{symbol}.csv"
            item = source["acquisition"][symbol]
            if _sha(path) != item["sha256"]:
                raise ValueError(f"Staging bytes changed since acquisition: {symbol}")
            parts.append(_read_csv(path))
        panel, coverage = _checked_panel(pd.concat(parts, ignore_index=True), symbols, sessions)
        finished = datetime.now(timezone.utc) if now is None else now
        if finished.astimezone(ET).date() != as_of:
            raise ValueError("The New York session date changed during collection")
        _check_acquisition(source["acquisition"], coverage, close, finished)
        with _staged_csv(panel, out) as temp:
            digest = _sha(temp)
            target = out / "panel.csv"
            if target.exists():
                if _sha(target) != digest:
                    raise ValueError("An unpublished panel with different content occupies the destination")
            else:
                os.link(temp, target)
            meta = {"schema_version": 1, "as_of_session": str(as_of), "bar_close_et": close.isoformat(),
                    "completed_utc": finished.astimezone(timezone.utc).isoformat(), "download_start": str(start),
                    "end_exclusive": config["download_end_exclusive"], "provider": source["source"],
                    "acquisition": source["acquisition"], "equities": list(equities), "benchmark": BENCHMARK,
                    "registration_sha256": _sha(REGISTRATION), "panel_sha256": digest, "rows": len(panel),
                    "symbols": len(symbols), "expected_sessions": len(sessions), "per_symbol": coverage,
                    "calendar_source": CALENDAR_URL, "adjustment_source": ADJUSTMENT_URL,
                    "retrieval_options": {"interval": "1d", "auto_adjust": False, "actions": True, "repair": False},
                    "price_basis": "Yahoo split-adjusted OHLC, dividend- and split-adjusted adj_close, provider volume. "
                                   "Apply no second split adjustment. Source overrides, if present, are in acquisition.",
                    "limitations": "Historical prices can be revised. This archive contains no forward return labels."}
            publish_json(out / "provenance.json", meta)
        return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, type=date.fromisoformat)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        receipt = freeze(args.as_of, args.output_dir)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({k: receipt[k] for k in ("as_of_session", "panel_sha256", "rows", "symbols", "expected_sessions")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
