from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import sys
from datetime import datetime

import pandas as pd
import pytest

from src.factor_lab.download import fetch_panel
from src.kline_close_bar import ET, ConflictingClose, IncompleteClose, prepare_close
from src import kline_market


DAY = pd.Timestamp("2026-12-04", tz=ET)
REQUEST = {"end": "2026-12-05"}


def bars():
    return pd.DataFrame(
        {"Open": [100., 104.], "High": [106., 106.], "Low": [99., 102.],
         "Close": [104., 103.], "Adj Close": [103.5, 103.], "Volume": [120., 150.],
         "Dividends": [0., 0.5], "Stock Splits": [0., 0.]},
        index=pd.DatetimeIndex([DAY - pd.Timedelta(days=1), DAY]))


@pytest.mark.parametrize("defect", ["null", "missing", "zero volume"])
def test_retry_exact_session_with_whole_bar_and_actions(defect):
    recent = bars()
    original = recent.copy()
    if defect == "missing":
        original = original.iloc[:-1]
    elif defect == "null":
        original.loc[DAY, ["Close", "Open"]] = [float("nan"), 103.8]
    else:
        original.loc[DAY, "Volume"] = 0
    ticker = Mock()
    ticker.return_value.history.return_value = recent
    with patch.dict(sys.modules, yfinance=SimpleNamespace(Ticker=ticker)):
        result, source = prepare_close("X", original, REQUEST)
        unchanged, receipt = prepare_close("X", recent, REQUEST)
        assert unchanged is recent and receipt is None
    pd.testing.assert_frame_equal(result, recent)
    assert (source["primary_bar"] is None) == (defect == "missing")
    assert source["replacement_bar"]["Dividends"] == 0.5
    assert source["overlap_session"] == "2026-12-03"
    ticker.return_value.history.assert_called_once_with(
        start="2026-11-24", end="2026-12-05", auto_adjust=False, actions=True, repair=False,
        interval="1d", timeout=20, raise_errors=True)


@pytest.mark.parametrize("defect", ["wrong date", "changed units", "missing action", "zero volume", "timezone", "ohlc"])
def test_recovery_rejects_unverifiable_data(defect):
    original, recent = bars(), bars()
    original.at[DAY, "Close"] = float("nan")
    if defect == "wrong date":
        recent = recent.iloc[:-1]
    elif defect == "changed units":
        recent.iloc[0, recent.columns.get_loc("Adj Close")] = 51.75
    elif defect == "missing action":
        recent.at[DAY, "Stock Splits"] = float("nan")
    elif defect == "zero volume":
        recent.at[DAY, "Volume"] = 0
    elif defect == "timezone":
        recent.index = recent.index.tz_convert("UTC")
    else:
        recent.at[DAY, "High"] = 99.
    ticker = Mock()
    ticker.return_value.history.return_value = recent
    expected = ConflictingClose if defect == "changed units" else IncompleteClose
    with patch.dict(sys.modules, yfinance=SimpleNamespace(Ticker=ticker)), pytest.raises(expected) as failure:
        prepare_close("X", original, REQUEST)
    assert failure.value.observations["primary_bar"]["Close"] is None
    ticker.return_value.history.assert_called_once()


def test_restart_repairs_missing_recent_bar_and_records_persistent_nulls(tmp_path):
    cfg = {"symbols": [], "benchmark": "SPY", "download_start": "2026-01-01",
           "download_end_exclusive": REQUEST["end"], "status": "test", "limitations": ""}
    recent = bars()
    bad = recent.copy()
    bad.at[DAY, "Close"] = float("nan")
    ticker = Mock()
    ticker.return_value.history.side_effect = [recent.iloc[:-1], bad, bad, bad, recent]
    yf = SimpleNamespace(Ticker=ticker, set_tz_cache_location=lambda *_: None, __version__="test")
    options = dict(prepare_history=prepare_close, required_session=DAY.tz_localize(None))
    with patch.dict(sys.modules, yfinance=yf):
        fetch_panel(cfg, tmp_path)
        with pytest.raises(RuntimeError, match="1 requested symbols failed"):
            fetch_panel(cfg, tmp_path, **options)
        evidence = json.loads((tmp_path / "failures.json").read_bytes())["failures"][0]["observations"]
        assert evidence["primary_bar"]["Close"] is None and evidence["replacement_bar"]["Close"] is None
        panel, source = fetch_panel(cfg, tmp_path, **options)
        assert source["acquisition"]["SPY"]["daily_bar_recovery"]["replacement_bar"]["Volume"] == 150
        assert panel["close"].tolist() == [104., 103.]
        assert len(fetch_panel(cfg, tmp_path, **options)[0]) == 2
        assert ticker.return_value.history.call_count == 5


@pytest.mark.parametrize(("field", "primary_value", "replacement_value"), [
    ("Stock Splits", 2., 0.), ("Stock Splits", 0., 2.),
    ("Dividends", .5, 0.), ("Dividends", 0., .5),
    ("Dividends", .5, .500000001), ("Stock Splits", 2., 2.000000001)])
def test_reject_known_action_conflicts(field, primary_value, replacement_value):
    original, recent = bars(), bars()
    original.at[DAY, "Close"] = float("nan")
    original.at[DAY, field] = primary_value
    recent.at[DAY, field] = replacement_value
    ticker = Mock()
    ticker.return_value.history.return_value = recent
    with patch.dict(sys.modules, yfinance=SimpleNamespace(Ticker=ticker)), pytest.raises(ConflictingClose) as error:
        prepare_close("X", original, REQUEST)
    observed = error.value.observations
    assert observed["primary_bar"][field] == primary_value
    assert observed["replacement_bar"][field] == replacement_value


def test_missing_primary_action_and_revised_price_can_use_complete_replacement():
    primary, recent = bars(), bars()
    primary.loc[DAY, ["Dividends", "Open"]] = [float("nan"), 103.]
    ticker = Mock()
    ticker.return_value.history.return_value = recent
    with patch.dict(sys.modules, yfinance=SimpleNamespace(Ticker=ticker)):
        recovered, receipt = prepare_close("X", primary, REQUEST)
    pd.testing.assert_frame_equal(recovered, recent)
    assert receipt["primary_bar"]["Dividends"] is None
    assert receipt["replacement_bar"]["Dividends"] == .5


@pytest.mark.parametrize("field,age", [("Stock Splits", 0), ("Adj Close", 1), ("Dividends", 2)])
def test_known_conflict_precedes_missing_fields(field, age):
    primary = bars().reindex(pd.date_range(DAY-pd.Timedelta(days=2), DAY, tz=ET)).bfill()
    recent = primary.copy()
    primary.at[DAY, "Close"] = float("nan")
    recent.at[DAY, "Volume"] = float("nan")
    conflict_day = DAY-pd.Timedelta(days=age)
    recent.at[conflict_day, field] = primary.at[conflict_day, field] + 1.
    ticker = Mock()
    ticker.return_value.history.return_value = recent
    with patch.dict(sys.modules, yfinance=SimpleNamespace(Ticker=ticker)), pytest.raises(ConflictingClose) as failure:
        prepare_close("X", primary, REQUEST)
    conflict = failure.value.observations["conflict"]
    assert conflict["session"] == str(conflict_day.date()) and conflict["field"] == field
    assert conflict["primary_bar"][field] != conflict["replacement_bar"][field]


def test_conflicting_close_does_not_freeze_and_is_not_retryable(tmp_path):
    primary, retry = bars(), bars()
    primary.loc[DAY, ["Close", "Stock Splits"]] = [float("nan"), 2.]
    retry.at[DAY, "Stock Splits"] = 0.
    ticker = Mock()
    ticker.return_value.history.side_effect = [primary, retry, bars()]
    yf = SimpleNamespace(Ticker=ticker, set_tz_cache_location=lambda *_: None, __version__="test")
    with patch.dict(sys.modules, yfinance=yf), patch.object(kline_market, "load_symbols", return_value=("X",)):
        with pytest.raises(RuntimeError, match="1 requested symbols failed"):
            kline_market.freeze(DAY.date(), tmp_path, now=datetime(2026, 12, 4, 17, tzinfo=DAY.tz))
    failures = json.loads((tmp_path / "staging/failures.json").read_bytes())["failures"]
    assert [(f["symbol"], f["type"]) for f in failures] == [("X", "ConflictingClose")]
    assert not (tmp_path / "staging/X.csv").exists()
    assert not (tmp_path / "panel.csv").exists()
    assert not (tmp_path / "provenance.json").exists()
