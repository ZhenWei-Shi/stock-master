from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src import kline_market as market


DAY = date(2026, 11, 30)
NOW = datetime(2026, 11, 30, 17, tzinfo=market.ET)


def bars(sessions, symbols=("V", "SPY")):
    return pd.DataFrame([dict(date=pd.Timestamp(day), symbol=s, open=10., high=11., low=9., close=10.,
                              adj_close=10., volume=100., dividend=0., split=0.)
                         for day in sessions for s in symbols])


def fake_fetch(config, staging):
    staging.mkdir(exist_ok=True)
    _, sessions = market.expected_dates(DAY)
    panel = bars(sessions)
    receipt = {}
    for symbol, part in panel.groupby("symbol"):
        p = staging / f"{symbol}.csv"
        part.to_csv(p, index=False)
        receipt[symbol] = dict(symbol=symbol, retrieved_at_utc=NOW.isoformat(),
                               rows=len(part), sha256=market._sha(p))
    return panel, dict(source="fixture", acquisition=receipt)


def test_freeze_idempotency_offline_and_immutable_recovery(tmp_path):
    with patch.object(market, "load_symbols", return_value=("V",)), patch.object(market, "_fetch", side_effect=fake_fetch) as query:
        original = market.freeze(DAY, tmp_path, now=NOW)
        before = (tmp_path / "panel.csv").stat().st_mtime_ns
        # Completed archives can be verified in subsequent days without a download.
        assert market.freeze(DAY, tmp_path, now=NOW + timedelta(days=1)) == original
        assert (tmp_path / "panel.csv").stat().st_mtime_ns == before
        assert query.call_count == 1
        # Simulate power loss after linking panel.csv but before publishing the receipt.
        (tmp_path / "provenance.json").unlink()
        recovered = market.freeze(DAY, tmp_path, now=NOW)
        assert recovered["panel_sha256"] == original["panel_sha256"]
        assert (tmp_path / "panel.csv").stat().st_mtime_ns == before
        (tmp_path / "panel.csv").write_bytes(b"tampered")
        with pytest.raises(ValueError, match="SHA256"):
            market.freeze(DAY, tmp_path, now=NOW)
        assert query.call_count == 2
        with pytest.raises(ValueError, match="date, universe"):
            market.freeze(DAY + timedelta(days=1), tmp_path, now=NOW + timedelta(days=1))


def test_orphan_mismatch_and_acquisition_failure_do_not_publish(tmp_path):
    orphan = tmp_path / "panel.csv"
    orphan.write_bytes(b"earlier unrelated data")
    with patch.object(market, "load_symbols", return_value=("V",)), patch.object(market, "_fetch", side_effect=fake_fetch):
        with pytest.raises(ValueError, match="unpublished panel"):
            market.freeze(DAY, tmp_path, now=NOW)
    assert orphan.read_bytes() == b"earlier unrelated data"
    assert not (tmp_path / "provenance.json").exists()
    with patch.object(market, "_fetch", side_effect=RuntimeError("no complete cache")):
        with pytest.raises(RuntimeError, match="no complete cache"):
            market.freeze(DAY, tmp_path, now=NOW)
    assert not (tmp_path / "provenance.json").exists()


def test_partial_stock_history_is_disclosed_and_missing_spy_or_current_stock_rejected():
    _, sessions = market.expected_dates(DAY)
    frame = bars(sessions)
    first_day, second_day = pd.Timestamp(sessions[0]), pd.Timestamp(sessions[1])
    absent = (frame.symbol == "V") & (frame.date == first_day)
    frame.loc[(frame.symbol == "V") & (frame.date == second_day), "volume"] = 0
    _, coverage = market._checked_panel(frame[~absent], ("V", "SPY"), sessions)
    assert coverage["V"]["missing_sessions"] == [str(sessions[0])]
    assert coverage["V"]["zero_volume"] == [str(sessions[1])]
    for drop, message in [((frame.symbol == "SPY") & (frame.date == first_day), "SPY"),
                          ((frame.symbol == "V") & (frame.date == pd.Timestamp(DAY)), "closing bar"),
                          (frame.symbol == "V", "registered universe")]:
        with pytest.raises(ValueError, match=message):
            market._checked_panel(frame[~drop], ("V", "SPY"), sessions)
    frame.loc[(frame.symbol == "SPY") & (frame.date == first_day), "volume"] = 0
    with pytest.raises(ValueError, match="SPY"):
        market._checked_panel(frame, ("V", "SPY"), sessions)


def test_closed_session_gate_and_registered_equities(tmp_path):
    symbols = market.load_symbols()
    assert len(set(symbols)) == 50 and "SPY" not in symbols and tuple(sorted(symbols)) == symbols
    start, sessions = market.expected_dates(DAY)
    assert start == date(2025, 12, 1) and len(sessions) == 251
    assert date(2026, 11, 26) not in sessions and date(2026, 11, 27) in sessions
    assert date(2027, 12, 31) in market.expected_dates(date(2027, 12, 31))[1]
    half = date(2026, 11, 27)
    assert market.closed_session(half, [half], NOW).hour == 13
    with patch.object(market, "_fetch") as query:
        for day, now in [(DAY, NOW.replace(hour=15)), (DAY, NOW + timedelta(days=1)),
                         (date(2026, 11, 26), NOW), (half, NOW.replace(day=27, hour=12)),
                         (date(2026, 12, 1), NOW)]:
            with pytest.raises(ValueError):
                market.freeze(day, tmp_path, now=now)
        query.assert_not_called()


def test_concurrent_lock_excludes_second_collector_releases_after_error(tmp_path):
    lock = tmp_path / ".market.lock"
    with pytest.raises(RuntimeError, match="interrupted"):
        with market._archive_lock(lock):
            with pytest.raises(TimeoutError):
                with market._archive_lock(lock, wait_seconds=0):
                    pytest.fail("overlapping collection")
            raise RuntimeError("interrupted")
    with market._archive_lock(lock, wait_seconds=0):
        pass


def test_visa_review_bound_to_day_units_and_valid_source_revisions():
    dates = pd.DatetimeIndex(["2026-11-30", "2026-12-01"], tz=market.ET)
    source = pd.DataFrame(dict(Open=[431., 425.], High=[430.91, 429.], Low=[425.81, 424.],
                               Close=[428.75, 427.], Volume=[13679202, 1000], Dividends=[0., 0.78]),
                          index=dates)
    source["Adj Close"] = [427.97, 427.]
    source["Stock Splits"] = 0.
    valid, change = market._reviewed_visa_bar(source)
    assert valid.iloc[0][["high", "volume", "adj_close"]].tolist() == [431., 13703144., 427.97]
    assert change["rejected_yahoo_row"]["volume"] == 13679202
    # A provider's corrected valid OHLCV wins, with no issuer substitution.
    corrected = source.copy()
    corrected.loc[dates[0], ["High", "Volume"]] = [431.01, 13775000.]
    valid, change = market._reviewed_visa_bar(corrected)
    assert change is None and valid.iloc[0].volume == 13775000.
    with pytest.raises(ValueError, match="missing or duplicated"):
        market._reviewed_visa_bar(source.iloc[1:])
    for field, i, value in [("Open", 0, 434.), ("Stock Splits", 1, 2.), ("Dividends", 0, 1.)]:
        changed = source.copy()
        changed.loc[dates[i], field] = value
        with pytest.raises(ValueError, match="source review"):
            market._reviewed_visa_bar(changed)
