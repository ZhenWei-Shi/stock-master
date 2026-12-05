from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import sys

import pandas as pd
import pytest

from src.factor_lab.download import fetch_panel
from src.kline_close_bar import ET, IncompleteClose, prepare_close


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
    with patch.dict(sys.modules, yfinance=SimpleNamespace(Ticker=ticker)), pytest.raises(IncompleteClose) as failure:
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
