"""Optional raw-SIP check for a small number of inconsistent Yahoo daily bars."""
from datetime import datetime, time, timezone
import json
import math
from pathlib import Path
import re
import subprocess

import pandas as pd

from .factor_lab.cache import OHLC_TOLERANCE
from .kline_close_bar import IncompleteClose, prepare_close
from .kline_reviewed_bars import apply_reviewed_bar
from .session_research.market import ET, SYMBOL, daily_row

ACCESS = Path(__file__).resolve().parents[2] / "sip-market.json"


def _sip_shell(config):
    """Use the task owner's explicit executable, never the interactive PATH."""
    path = config.get("powershell")
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError("SIP PowerShell path not configured")
    shell = Path(path)
    if (not shell.is_absolute() or shell.name.lower() != "pwsh.exe"
            or path.startswith(("\\\\", "//")) or not shell.is_file()):
        raise ValueError("SIP PowerShell executable unavailable")
    return shell


def read_sip(access, symbol, day, closing):
    if not SYMBOL.fullmatch(symbol):
        raise ValueError("unexpected symbol")
    config = json.loads(access.read_text(encoding="utf-8-sig"))
    credential = Path(config["credential_file"])
    if not credential.is_absolute() or not credential.is_file():
        raise ValueError("unavailable paper market data access")
    start = datetime.combine(day, time(), ET)
    end = datetime.combine(day, closing, ET)
    cmd = [str(_sip_shell(config)), "-NoProfile", "-NonInteractive", "-File", str(Path(__file__).with_name("kline_sip.ps1")),
           "-CredentialFile", str(credential), "-Symbol", symbol,
           "-StartUtc", start.astimezone(timezone.utc).isoformat(),
           "-EndUtc", end.astimezone(timezone.utc).isoformat()]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=22, text=True, encoding="utf-8")
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("SIP reader unavailable: " + type(exc).__name__) from None
    if result.returncode:
        code = re.fullmatch(r"SIP HTTP [1-5][0-9]{2}", result.stderr.strip())
        raise ValueError(code.group() if code else "SIP access or transport unavailable")
    response = json.loads(result.stdout)
    if response.get("next_page_token") or set(response["bars"]) != {symbol}:
        raise ValueError("ambiguous daily SIP response")
    return daily_row(response["bars"][symbol], day)


class CrossCheck:
    """One budget per acquisition. Missing data or disagreements never shrink the pool."""

    def __init__(self, session, early_closes, access=ACCESS, reader=read_sip):
        self.session = session
        self.early_closes = early_closes
        self.access = access
        self.reader = reader
        self.remaining = 3

    def prepare(self, symbol, history, request):
        try:
            return prepare_close(symbol, history, request)
        except IncompleteClose as exc:
            # Two incomplete Yahoo observations may only be resolved if the primary
            # has all non-close fields and agrees with a timestamped official close.
            if not self.access.is_file():
                raise
            stamp = self.session.tz_localize(ET)
            if stamp not in history.index:
                raise
            row = history.loc[stamp]
            if (not pd.isna(row["Close"]) or any(pd.isna(row[k]) for k in
                    ("Open", "High", "Low", "Volume", "Dividends", "Stock Splits"))):
                raise
            if not exc.observations.get("overlap_verified"):
                raise
            other = exc.observations.get("replacement_bar") or {}
            for field in ("Open", "High", "Low", "Dividends", "Stock Splits"):
                value = other.get(field)
                if value is not None and not math.isclose(value, row[field], abs_tol=.0001, rel_tol=0):
                    raise
            if (other.get("Close") is not None or other.get("Adj Close") is not None
                    or (other.get("Volume") is not None and
                        not math.isclose(other["Volume"], row["Volume"], rel_tol=.05))):
                raise
            return history, dict(exc.observations, requires_second_source=True)

    def review(self, symbol, panel):
        issuer = apply_reviewed_bar(symbol, panel)
        if not self.access.is_file():
            return issuer
        bad = ((panel.high < panel[["open", "close"]].max(axis=1) - OHLC_TOLERANCE)
               | (panel.low > panel[["open", "close"]].min(axis=1) + OHLC_TOLERANCE)
               | panel.close.isna())
        if not bad.any():
            return issuer
        if panel.date.duplicated().any() or not panel.date.is_monotonic_increasing:
            raise ValueError("ambiguous history for daily source check")
        overrides = []
        for index, row in panel.loc[bad].iterrows():
            if self.remaining == 0:
                raise ValueError("daily source check budget exhausted")
            self.remaining -= 1
            info = self.resolve(symbol, panel, row)
            for field, value in info["sip_raw_daily"].items():
                panel.at[index, field] = value
            if pd.isna(row.adj_close):
                panel.at[index, "adj_close"] = info["sip_raw_daily"]["close"]
            overrides.append(info)
        return {"issuer_review": issuer, "sip_cross_checks": overrides}

    def resolve(self, symbol, panel, row):
        # Lazy import keeps the offline market archive reader independent.
        from .session_research.recovery import regular_close, verified_bar

        day = row.date.date()
        current = row.date == self.session
        if (row.date > self.session or (panel.loc[panel.date >= row.date, "split"] != 0).any()
                or row.dividend != 0 or not float(row.volume).is_integer() or row.volume <= 0):
            raise ValueError("incompatible split, dividend, date or volume")
        closing = time(13 if day in self.early_closes else 16)
        price, stamp = float(row.close), None
        if pd.isna(price):
            if not current or datetime.now(ET).date() != day:
                raise ValueError("unverified historical close")
            price, stamp = regular_close(symbol, day, closing)
        if not current and pd.isna(row.adj_close):
            raise ValueError("missing historical adjustment")
        if current and not pd.isna(row.adj_close) and not math.isclose(
                float(row.adj_close), price, abs_tol=.005, rel_tol=0):
            raise ValueError("inconsistent adjustment basis")
        raw = {k: float(row[k]) for k in ("open", "high", "low", "close", "volume", "dividend", "split", "adj_close")}
        stage = "sip_read"
        try:
            sip = self.reader(self.access, symbol, day, closing)
            stage = "sip_verify"
            verified_bar(raw, sip, price)
        except ValueError as exc:
            # The downloader records observations even for an unpublished panel.
            # Never attach credentials, paths, subprocess arguments or stderr.
            exc.observations = {
                "stage": stage, "bar_date": str(day),
                "missing_close": bool(pd.isna(row.close)),
                "bad_high": bool(row.high < max(row.open, price) - OHLC_TOLERANCE),
                "bad_low": bool(row.low > min(row.open, price) + OHLC_TOLERANCE),
            }
            raise
        return {"source": "Alpaca SIP 1Day raw", "symbol": symbol, "date": str(day),
                "observed_utc": datetime.now(timezone.utc).isoformat(),
                "yahoo": {k: v if math.isfinite(v) else None for k, v in raw.items()},
                "regular_close_check": price, "regular_time": stamp, "sip_raw_daily": sip}
