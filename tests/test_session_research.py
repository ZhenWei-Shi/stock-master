from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
import json

import pandas as pd
import pytest

from src.kline_rules import sha256
from src.session_research import market, risk, study
from src.session_research.market import ET, daily_row, session, split_bars
from src.session_research.recovery import repair_history, verified_bar
from src.session_research.segments import core_ratio

DAY = date(2026, 12, 14)
NEXT = date(2026, 12, 15)
CAL = {DAY: (time(9, 30), time(16)), NEXT: (time(9, 30), time(16)),
       date(2026, 12, 24): (time(9, 30), time(13))}


def et(text):
    return datetime.fromisoformat("2026-12-" + text).replace(tzinfo=ET)


@pytest.mark.parametrize("instant, expected_day, segment", [
    ("13T20:59", 13, "closed"), ("13T21:00", 14, "overnight"),
    ("14T00:00", 14, "overnight"), ("14T04:00", 14, "pre"),
    ("14T09:30", 14, "regular"), ("14T16:00", 14, "after"),
    ("14T20:00", 14, "closed"), ("14T21:00", 15, "overnight"),
    ("24T13:00", 24, "after"), ("24T22:00", 25, "closed"),
])
def test_trade_date(instant, expected_day, segment):
    assert session(et(instant), CAL) == (date(2026, 12, expected_day), segment)


def test_dst_and_missing_zone():
    d = date(2027, 3, 15)
    calendar = {d: (time(9, 30), time(16))}
    assert session(datetime.fromisoformat("2027-03-15T01:00:00+00:00"), calendar) == (d, "overnight")
    with pytest.raises(ValueError):
        session(datetime(2027, 3, 15), calendar)


def bar(instant, price, volume):
    return dict(t=et(instant).isoformat(), o=price, h=price, l=price, c=price, v=volume)


def test_core_excludes_other_sessions():
    items = [bar("13T21:00", 90, 5000), bar("14T04:00", 95, 200),
             bar("14T09:30", 100, 100), bar("14T15:30", 103, 11), bar("14T16:00", 120, 1)]
    days = split_bars(items, CAL)
    assert days[str(DAY)]["regular"]["volume"] == 111
    assert days[str(DAY)]["regular"]["high"] == 103
    assert days[str(DAY)]["overnight"]["volume"] == 5000
    assert core_ratio(days, [DAY], CAL) is None
    with pytest.raises(ValueError):
        split_bars([items[0], items[0]], CAL)


def test_ratio_requires_complete_history():
    dates = [DAY - timedelta(days=i) for i in reversed(range(21))]
    cal = {d: CAL[DAY] for d in dates}
    buckets = {str(d): {"regular": {"count": 13, "volume": 200 if d == DAY else 100}} for d in dates}
    assert core_ratio(buckets, dates, cal) == 2
    buckets[str(DAY)]["regular"]["count"] = 12
    assert core_ratio(buckets, dates, cal) is None


RAW = dict(open=102, high=101, low=97, close=99, dividend=0, split=0, volume=99)
SIP = dict(open=102, high=102, low=97, close=99, volume=100)


def test_repair_replaces_whole_bar():
    assert verified_bar(RAW, SIP, 99) == SIP
    assert verified_bar(dict(RAW, open=98, low=98.5, high=101),
                        dict(SIP, open=98, low=98, high=101), 99)["low"] == 98


@pytest.mark.parametrize("field, value", [("volume", 5), ("open", 100), ("high", 103),
                                          ("low", 90), ("dividend", 1), ("split", 2),
                                          ("volume", float("nan"))])
def test_conflict_rejected(field, value):
    with pytest.raises(ValueError):
        verified_bar(dict(RAW, **{field: value}), SIP, 99)


def test_sip_identity_and_range():
    row = dict(t="2026-12-14T05:00:00Z", o=102, h=102, l=97, c=99, v=100)
    assert daily_row([row], DAY) == SIP
    for rows in ([], [row, row], [dict(row, h=100)], [dict(row, v=0)], [dict(row, l=None)],
                 [dict(row, t="2026-12-14T00:00:00Z")]):
        with pytest.raises(ValueError):
            daily_row(rows, DAY)


def test_history_checked_without_double_adjustment(tmp_path):
    folder = tmp_path / "supplements" / str(DAY)
    folder.mkdir(parents=True)
    raw = pd.DataFrame([dict(RAW, date=pd.Timestamp(DAY)), dict(RAW, date=pd.Timestamp(NEXT))])
    with pytest.raises(ValueError):
        repair_history(raw, "AAA", tmp_path)
    from src.factor_lab.cache import REQUIRED_COLUMNS
    stored = dict(SIP, symbol="AAA", date=str(DAY), adj_close=99, dividend=0, split=0)
    pd.DataFrame([stored], columns=REQUIRED_COLUMNS).to_csv(folder / "panel.csv", index=False)
    proof = {"date": str(DAY), "panel_sha256": sha256(folder / "panel.csv"),
             "repairs": [{"date": str(DAY), "symbol": "AAA", "sip_raw_daily": SIP}]}
    (folder / "review.json").write_text(json.dumps(proof))
    changed = raw.copy()
    changed.loc[1, "split"] = 2
    with pytest.raises(ValueError):
        repair_history(changed, "AAA", tmp_path)
    assert len(repair_history(raw, "AAA", tmp_path)) == 1
    assert list(raw.high) == [102, 101]


def test_night_price_does_not_confirm_an_option_stop():
    now = et("14T21:45")
    tick = {"t": et("14T21:22").isoformat(), "p": 58.2}
    result = risk.assess(tick, now, CAL, NEXT, 58.3, {"paper": 59})
    assert result["short_put_at_or_below"] == ["paper"]
    assert "stop_breach" not in result and not result["move_alert"]
    assert risk.assess(dict(tick, p=61), now, CAL, NEXT, 58.3, {})["move_alert"]
    for stamp in ("14T20:59", "14T21:01", "14T21:47", "14T09:32"):
        with pytest.raises(ValueError):
            risk.assess(dict(tick, t=et(stamp).isoformat()), now, CAL, NEXT, 58.3, {})


def test_unavailable_quotes_are_unknown(monkeypatch):
    monkeypatch.setattr(risk, "exposure", lambda *args: ({"AAA"}, {}, []))
    client = SimpleNamespace(daily=lambda *args: {"AAA": []}, get=lambda *args, **kw: {"trades": {}})
    data = risk.observe(None, et("14T21:35"), CAL, client)
    assert data["status"] == "partial" and "AAA" in data["missing"] and not data["prices"]
    assert risk.observe(None, et("14T20:30"), CAL, None)["status"] == "outside_session"


def test_crossing_outcomes_not_counted_as_before_or_after():
    assert study.period(date(2026, 12, 4), DAY) == "transition"
    assert study.period(DAY, NEXT) == "after"
    assert study.period(date(2026, 11, 30), date(2026, 12, 3)) == "before"
    assert study.h4([])["after"]["mean_net_signal"] is None


def test_cursor_cycle_fails(monkeypatch):
    client = object.__new__(market.Market)
    monkeypatch.setattr(client, "get", lambda *a, **kw: dict(next_page_token="same", bars={}))
    with pytest.raises(ValueError, match="repeated"):
        client.daily({"ABC"}, DAY, time(16))
