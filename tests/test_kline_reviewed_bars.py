import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from src.kline_market import _fetch


def history(symbol):
    day = {"LMT": "2026-12-07", "V": "2026-11-30"}.get(symbol, "2026-12-07")
    bad = {"LMT": [627., 626.9199829101562, 613.52001953125, 618.239990234375, 753273.],
           "V": [431., 430.91, 425.81, 428.75, 13679202.]}
    dates = pd.DatetimeIndex([day, "2026-12-08"], tz="America/New_York")
    normal = [500., 503., 498., 501., 120000.]
    frame = pd.DataFrame([bad.get(symbol, normal), normal], index=dates,
                         columns=["Open", "High", "Low", "Close", "Volume"])
    frame["Adj Close"] = frame["Close"] * .99
    frame["Dividends"] = frame["Stock Splits"] = 0.
    return frame


def config(end):
    return dict(symbols=["LMT", "V"], benchmark="SPY", download_start="2026-11-30",
                download_end_exclusive=end, status="test", limitations="")


@pytest.mark.parametrize("rolling", [False, True])
def test_reviewed_rows_flow_through_collection_and_cache(tmp_path, rolling):
    # V and LMT can be bad in the same request. On the next session both are historical rows.
    end = "2026-12-09" if rolling else "2026-12-08"

    def source(symbol):
        frame = history(symbol)
        if not rolling:
            if symbol == "V":
                frame.index = pd.DatetimeIndex(["2026-11-30", "2026-12-07"], tz=frame.index.tz)
            else:
                frame = frame.iloc[:1]
        return Mock(history=Mock(return_value=frame))
    yf = SimpleNamespace(Ticker=Mock(side_effect=source), set_tz_cache_location=lambda *_: None, __version__="test")
    with patch.dict(sys.modules, yfinance=yf):
        panel, result = _fetch(config(end), tmp_path)
        cached, reused = _fetch(config(end), tmp_path)
    assert yf.Ticker.call_count == 3 and reused["acquisition"] == result["acquisition"]
    pd.testing.assert_frame_equal(panel, cached)
    row = panel[(panel.symbol == "LMT") & (panel.date == pd.Timestamp("2026-12-07"))].iloc[0]
    assert list(row[["open", "high", "low", "close", "volume"]]) == [627., 627., 613.52, 618.24, 749949.]
    assert row.adj_close == pytest.approx(618.239990234375 * .99)
    override = result["acquisition"]["LMT"]["source_override"]
    assert override["rejected_yahoo_row"]["high"] == 626.9199829101562
    assert override["issuer_regular_session_ohlcv"]["volume"] == 749949
    assert "source_override" in result["acquisition"]["V"] and "source_override" not in result["acquisition"]["SPY"]


@pytest.mark.parametrize("defect", ["valid revision", "outside window", "different price", "split later",
                                    "action on day", "other bad day", "duplicate"])
def test_lmt_correction_is_narrow(tmp_path, defect):
    frame = history("LMT")
    if defect == "valid revision":
        frame.iloc[0, frame.columns.get_loc("High")] = 627.05
    elif defect == "outside window":
        frame = frame.iloc[1:]
    elif defect == "different price":
        frame.iloc[0, frame.columns.get_loc("Low")] = 614.
    elif defect == "split later":
        frame.iloc[1, frame.columns.get_loc("Stock Splits")] = 2.
    elif defect == "action on day":
        frame.iloc[0, frame.columns.get_loc("Dividends")] = 1.
    elif defect == "other bad day":
        frame.iloc[1, frame.columns.get_loc("High")] = 470.
    else:
        frame = pd.concat([frame.iloc[:1], frame])
    cfg = config("2026-12-09")
    cfg.update(symbols=[], benchmark="LMT")
    yf = SimpleNamespace(Ticker=lambda _: Mock(history=Mock(return_value=frame)), set_tz_cache_location=lambda *_: None,
                         __version__="test")
    with patch.dict(sys.modules, yfinance=yf):
        if defect in ("valid revision", "outside window"):
            result, meta = _fetch(cfg, tmp_path)
            assert "source_override" not in meta["acquisition"]["LMT"]
            if defect == "valid revision":
                assert result.iloc[0].volume == 753273 and result.iloc[0].high == 627.05
        else:
            with pytest.raises(RuntimeError, match="1 requested symbols failed"):
                _fetch(cfg, tmp_path)
            assert json.loads((tmp_path / "failures.json").read_bytes())["failures"][0]["symbol"] == "LMT"
            assert not (tmp_path / "LMT.csv").exists()
