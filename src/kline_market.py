"""Freeze a complete, immutable one-year daily-bar input for a post-close screen."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
import errno
import hashlib
import json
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
from .factor_lab.publication import publish_json
from .kline_crosscheck import CrossCheck
from .kline_reviewed_bars import apply_reviewed_bar  # public compatibility for archived review tools
from .kline_session_gap import recover_session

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


def _fetch(config, staging):
    session = pd.Timestamp(config["download_end_exclusive"]) - pd.Timedelta(days=1)
    check = CrossCheck(session, EARLY_CLOSES)
    return fetch_panel(config, staging, prepare_history=check.prepare, required_session=session,
                       review_bar=check.review)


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


def _assemble(parts, source, staging, symbols, sessions, deadline, close, now):
    raw = pd.concat(parts, ignore_index=True)
    if set(sessions).issubset(set(parts[-1].date.dt.date)):
        return _checked_panel(raw, symbols, sessions)
    # Never repair an untrusted primary receipt. Keep its bytes, acquisition
    # time and hash separate from any verified, derived per-symbol CSV.
    counts = {s: {"rows": len(p)} for s, p in zip(symbols, parts)}
    _check_acquisition(source["acquisition"], counts, close, now or datetime.now(timezone.utc))
    recovered, checks = recover_session(validate_panel(raw), symbols, sessions, staging, deadline)
    panel, coverage = _checked_panel(recovered, symbols, sessions)
    if checks:
        verified = staging / "verified"
        verified.mkdir(exist_ok=True)
        for symbol, rows in panel.groupby("symbol"):
            primary = source["acquisition"][symbol]
            proof = checks[symbol]
            with _staged_csv(rows, verified) as path:
                digest = _sha(path)
                os.replace(path, verified / f"{symbol}.csv")
            source["acquisition"][symbol] = {
                "symbol": symbol, "retrieved_at_utc": proof["retrieved_at_utc"], "sha256": digest,
                "rows": len(rows), "primary": primary, "history_recovery": proof,
                "staged_csv": f"verified/{symbol}.csv"}
    return panel, coverage


def freeze(as_of: date, out: Path, *, now: datetime | None = None) -> dict:
    deadline = clock.monotonic() + 260  # Leave time within the existing 300 s collector limit.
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
            part = _read_csv(path)
            if set(part.symbol) != {symbol}:
                raise ValueError(f"Staging symbol mismatch: {symbol}")
            parts.append(part)
        panel, coverage = _assemble(parts, source, staging, symbols, sessions, deadline, close, now)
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
