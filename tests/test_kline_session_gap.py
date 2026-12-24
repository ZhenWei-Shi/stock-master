"""Session gaps must remain distinct from unavailable current closes."""
from datetime import date, datetime, timedelta
import json
from types import SimpleNamespace
from unittest.mock import Mock
import sys
import time

import pandas as pd
import pytest

from src import kline_market as market, kline_session_gap as gap
from src.kline_close_bar import FIELDS


DAY = date(2026, 12, 23)
NOW = datetime(2026, 12, 23, 17, 15, tzinfo=market.ET)
DAYS = market.expected_dates(DAY)[1]
SYMBOLS = ("X", "SPY")


def primary():
    return pd.DataFrame([dict(date=pd.Timestamp(day), symbol=s, open=10., high=11., low=9.,
                              close=10., adj_close=10., volume=100., dividend=0., split=0.)
                         for s in SYMBOLS for day in DAYS if day != DAYS[-2]])


def short():
    return pd.DataFrame([[10., 11., 9., 10., 10., v, 0., 0.] for v in (100., 180., 100.)],
                        index=pd.DatetimeIndex(DAYS[-3:], tz=market.ET), columns=FIELDS)


def fetch(config, staging):
    staging.mkdir(exist_ok=True)
    receipts = {}
    for s, part in primary().groupby("symbol"):
        path = staging / (s + ".csv")
        part.to_csv(path, index=False)
        receipts[s] = dict(symbol=s, retrieved_at_utc=NOW.isoformat(), rows=len(part), sha256=market._sha(path))
    return None, dict(source="fixture", acquisition=receipts)


@pytest.fixture
def source(monkeypatch):
    monkeypatch.setattr(market, "_fetch", fetch)
    monkeypatch.setattr(market, "load_symbols", lambda: SYMBOLS[:-1])
    monkeypatch.setattr(gap, "datetime", SimpleNamespace(now=lambda tz: NOW + timedelta(seconds=1)))
    ticker = Mock()
    ticker.return_value.history.return_value = short()
    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=ticker))
    return ticker


def test_bounded_recovery_preserves_original_and_reopens_offline(tmp_path, source):
    receipt = market.freeze(DAY, tmp_path, now=NOW + timedelta(seconds=2))
    assert receipt["rows"] == len(DAYS)*len(SYMBOLS)
    for symbol, item in receipt["acquisition"].items():
        assert item["primary"]["sha256"] == market._sha(tmp_path / "staging" / (symbol + ".csv"))
        assert item["sha256"] == market._sha(tmp_path / "staging" / item["staged_csv"])
        assert item["history_recovery"]["observed"][1]["volume"] == 180
        assert item["history_recovery"]["missing_sessions"] == ["2026-12-22"]
    assert market.freeze(DAY, tmp_path, now=NOW + timedelta(days=1)) == receipt
    assert source.call_count == 2
    source.return_value.history.assert_called_with(
        start="2026-12-21", end="2026-12-24", interval="1d", prepost=False, auto_adjust=False,
        actions=True, repair=False, timeout=5, raise_errors=True)


@pytest.mark.parametrize("index,field,value", [
    (0, "Open", 10.1), (2, "Adj Close", 9.), (2, "Volume", 101.), (0, "Dividends", .2),
    (2, "Stock Splits", 2.), (1, "Stock Splits", 2.), (1, "Dividends", .2),
    (1, "Volume", 0.), (1, "Volume", 1.1), (1, "Low", 11.), (1, "High", float("nan")),
    (1, "Adj Close", float("inf"))])
def test_ambiguous_bar_blocks_entire_pool(tmp_path, source, index, field, value):
    broken = short()
    broken.at[broken.index[index], field] = value
    source.return_value.history.side_effect = [short(), broken]
    with pytest.raises(RuntimeError, match="2 requested symbols failed"):
        market.freeze(DAY, tmp_path, now=NOW + timedelta(seconds=2))
    failures = json.loads((tmp_path / "staging/failures.json").read_text())["failures"]
    assert {f["symbol"] for f in failures} == set(SYMBOLS)
    assert all(f["type"] == "HistoricalSessionGap" for f in failures)
    assert not (tmp_path / "panel.csv").exists() and not (tmp_path / "provenance.json").exists()


@pytest.mark.parametrize("reason", ["missing", "duplicate", "timezone", "timeout", "calendar",
                                    "older", "volume", "mixed", "budget"])
def test_gap_remains_identifiable_without_retry_permission(tmp_path, source, reason):
    frame = primary()
    budget = 100
    fresh = short()
    if reason == "missing":
        fresh = fresh.iloc[[0, 2]]
    if reason == "duplicate":
        fresh = fresh.iloc[[0, 1, 1, 2]]
    if reason == "timezone":
        fresh.index = fresh.index.tz_localize(None)
    if reason == "timeout":
        source.return_value.history.side_effect = TimeoutError("must not log private details")
    if reason == "calendar":
        frame = frame[frame.date != pd.Timestamp(DAYS[0])]
    if reason == "older":
        frame.loc[frame.date == pd.Timestamp(DAYS[0]), "date"] = pd.Timestamp(DAYS[-2])
    if reason == "volume":
        frame.loc[0, "volume"] = 0
    if reason == "mixed":
        frame = frame.iloc[1:]
    if reason == "budget":
        budget = 0
    source.return_value.history.return_value = fresh
    with pytest.raises(RuntimeError, match="SPY missing"):
        gap.recover_session(frame, SYMBOLS, DAYS, tmp_path, time.monotonic() + budget)
    raw = (tmp_path / "failures.json").read_text()
    assert "must not log" not in raw
    assert source.call_count == int(reason in ("missing", "duplicate", "timezone", "timeout"))
    for item in json.loads(raw)["failures"]:
        assert item["type"] == "HistoricalSessionGap"
        assert item["observations"]["session"] == str(DAY)
        assert item["observations"]["missing_sessions"]
