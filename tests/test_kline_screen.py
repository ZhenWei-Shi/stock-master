import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.kline_rules import ScreenPanel, compare
from src.kline_screen import daily, period_result


def bars(dates):
    return pd.DataFrame(
        [(d, s, 100., 101., 99., 100., 100., 100, 0., 0.)
         for d in dates for s in ("AAA", "BBB", "SPY")],
        columns=["date", "symbol", "open", "high", "low", "close", "adj_close", "volume", "dividend", "split"])


def test_closed_breakout_exact_volume_and_excluded_current_high():
    dates = pd.bdate_range(end="2026-11-30", periods=120)
    frame = bars(dates)
    a = (frame.date == dates[-1]) & (frame.symbol == "AAA")
    b = (frame.date == dates[-1]) & (frame.symbol == "BBB")
    frame.loc[a, ["close", "high", "volume"]] = [102., 120., 150]
    frame.loc[b, ["close", "high", "volume"]] = [101., 110., 150]
    result = ScreenPanel(frame, ["AAA", "BBB"])
    assert result.freeze(118)["groups"]["eligible"] == []
    signal = result.freeze(119)
    assert signal["groups"] == {"eligible": ["AAA", "BBB"], "A": ["AAA"], "B": ["AAA"], "C": ["AAA"]}
    assert signal["stocks"]["AAA"]["prior_high"] == 101.
    assert signal["stocks"]["BBB"]["reason"] == "close_not_above_prior_high"


def test_zero_volume_resets_eligibility_and_ema():
    dates = pd.bdate_range("2018-01-01", periods=250)
    frame = bars(dates)
    a = (frame.date == dates[129]) & (frame.symbol == "AAA")
    frame.loc[a, "volume"] = 0
    frame.loc[(frame.date == dates[248]) & (frame.symbol == "AAA"), ["close", "high"]] = [102, 103]
    panel = ScreenPanel(frame, ["AAA", "BBB"])
    assert "AAA" not in panel.freeze(248)["groups"]["eligible"]
    assert "AAA" in panel.freeze(249)["groups"]["eligible"]


def test_macd_agrees_with_existing_indicator_on_seen_bars():
    from src.cold_model import _calc_macd_hist

    dates = pd.bdate_range("2021-01-01", periods=145)
    frame = bars(dates)
    prices = 100 + np.sin(np.arange(len(dates)) / 8)
    frame.loc[frame.symbol == "AAA", "close"] = prices
    panel = ScreenPanel(frame, ["AAA", "BBB"])
    expected = _calc_macd_hist(pd.Series(prices, index=dates))
    np.testing.assert_allclose(panel.details["macd_hist"].AAA.iloc[119:], expected.iloc[119:])


def test_horizon_adjusted_open_and_missing_parent_outcome():
    dates = pd.bdate_range("2019-01-01", periods=150)
    frame = bars(dates)
    a = frame.symbol == "AAA"
    frame.loc[(frame.date == dates[120]) & a, ["high", "close", "volume"]] = [103, 102, 180]
    frame.loc[(frame.date == dates[126]) & a, "adj_close"] = 101.
    panel = ScreenPanel(frame, ["AAA", "BBB"])
    m = panel.members(120)
    draws = panel.draws(dates[120], m)
    ret = panel.forward_returns(120)
    ans = compare(ret, m, draws)
    assert ans["A"]["net"] == pytest.approx(.009)
    assert ans["A"]["excess_expected"] == pytest.approx(.005)
    ret[1] = np.nan
    assert compare(ret, m, draws)["A"]["status"] == "incomplete_outcomes"
    assert compare(ret, m, draws)["B"]["status"] == "evaluated"
    period = period_result(panel, str(dates[119].date()), str(dates[126].date()))
    assert set(period["by_signal_date"]) == {str(d.date()) for d in dates[119:121]}


def test_same_close_freezes_once_then_matures_only_registered_dates(tmp_path):
    dates = pd.bdate_range(end="2026-11-30", periods=120).append(pd.bdate_range("2026-12-01", periods=6))
    frame = bars(dates)
    frame.loc[(frame.date == dates[119]) & (frame.symbol == "AAA"), ["close", "high", "volume"]] = [102, 103, 150]
    ledger = tmp_path / "ledger"

    def run(i):
        d = dates[i].date()
        p = tmp_path / f"{d}.csv"
        frame[frame.date <= dates[i]].to_csv(p, index=False)
        return daily(p, ledger, d, ["AAA", "BBB"], datetime(d.year, d.month, d.day, 23, tzinfo=timezone.utc))

    initial = run(119)
    assert initial["pending"] == ["2026-11-30"]
    path = ledger / "signals" / "2026-11-30.json"
    raw = path.read_bytes()
    run(119)
    assert path.read_bytes() == raw and len(list(path.parent.glob("*.json"))) == 1
    assert run(124)["settled_now"] == []
    assert run(125)["settled_now"] == ["2026-11-30"]
    outcome = json.loads((ledger / "outcomes" / path.name).read_bytes())
    assert (outcome["entry"], outcome["exit"]) == ("2026-12-01", "2026-12-08")
    assert run(125)["settled_now"] == []
    frame.loc[(frame.date == dates[119]) & (frame.symbol == "AAA"), "volume"] = 149
    with pytest.raises(ValueError, match="Conflicting immutable"):
        run(119)
    assert path.read_bytes() == raw


def test_reject_backfill_or_intraday_before_io(tmp_path):
    day = pd.Timestamp("2026-11-30").date()
    for now in (datetime(2026, 12, 1, 22, tzinfo=timezone.utc), datetime(2026, 11, 30, 17, tzinfo=timezone.utc)):
        with pytest.raises(ValueError, match="Forward freeze"):
            daily(tmp_path / "missing", tmp_path, day, [], now)


def test_forward_freezes_complete_layers_when_one_control_is_unavailable(tmp_path):
    dates = pd.bdate_range(end="2026-11-30", periods=120).append(pd.bdate_range("2026-12-01", periods=6))
    panel = bars(dates)
    panel.loc[(panel.date == dates[119]) & (panel.symbol == "AAA"), ["close", "high", "volume"]] = [102, 103, 150]
    panel.loc[(panel.date == dates[120]) & (panel.symbol == "BBB"), "volume"] = 0
    ledger = tmp_path / "ledger"
    for d in (dates[119], dates[-1]):
        path = tmp_path / f"{d.date()}.csv"
        panel.loc[panel.date <= d].to_csv(path, index=False)
        now = datetime(d.year, d.month, d.day, 23, tzinfo=timezone.utc)
        receipt = daily(path, ledger, d.date(), ["AAA", "BBB"], now)
    assert receipt["unresolved"] == ["2026-11-30"]
    outcome = json.loads((ledger / "outcomes" / "2026-11-30.json").read_bytes())
    assert outcome["comparisons"]["A"]["status"] == "incomplete_outcomes"
    assert outcome["comparisons"]["B"]["status"] == "evaluated"
    assert daily(path, ledger, d.date(), ["AAA", "BBB"], now)["unresolved"] == ["2026-11-30"]
