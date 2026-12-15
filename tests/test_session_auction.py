from datetime import date, datetime, time, timedelta
from types import SimpleNamespace

import pytest

from src.session_research.auction import closing_check, closing_prints, ratio_check
from src.session_research.market import ET


CLOSE = datetime(2026, 11, 27, 13, tzinfo=ET)
ROW = {"relative_regular": 1.42, "regular": {"volume": 142}}


def trade(when, codes, size=30):
    return dict(c=codes, s=size, p=100.0, t=when.isoformat(), x="Q")


def test_cross_and_continuous_volume_use_matched_denominators():
    prints = [[{"volume": 10}]] * 20 + [[{"volume": 30}]]
    assert ratio_check(ROW, prints) == pytest.approx(172/110)
    assert ratio_check(ROW, prints[:20]) is None
    assert ratio_check(ROW, prints[:20] + [[]]) is None
    assert ratio_check(ROW, prints[:20] + [prints[-1] * 2]) is None
    assert ratio_check(dict(ROW, relative_regular=None), prints) is None


def test_cross_not_counted_twice_with_extended_or_official_message():
    pages = iter([dict(trades={"ABC": [trade(CLOSE, ["T"]), trade(CLOSE, ["M"])]}, next_page_token="p"),
                  dict(trades={"ABC": [trade(CLOSE, ["@", "6", "X"])]})])
    m = SimpleNamespace(get=lambda *a, **k: next(pages))
    result = closing_prints(m, ["ABC", "DEF"], CLOSE)
    assert result["DEF"] == [] and len(result["ABC"]) == 1
    assert result["ABC"][0]["volume"] == 30


@pytest.mark.parametrize("seconds,size", [(-1, 3), (60, 4), (0, -4), (1, 5.5)])
def test_invalid_closing_trade(seconds, size):
    t = trade(CLOSE + timedelta(seconds=seconds), ["6"], size)
    m = SimpleNamespace(get=lambda *a, **k: dict(trades={"ABC": [t]}))
    with pytest.raises(ValueError):
        closing_prints(m, ["ABC"], CLOSE)


def test_readback_and_source_binding(tmp_path):
    day = date(2026, 11, 27)
    days = [day - timedelta(days=i) for i in reversed(range(21))]
    cal = {d: (time(9, 30), time(13) if d == day else time(16)) for d in days}
    segments = dict(previous_dates=[str(d) for d in days[:-1]], stocks={"ABC": ROW})
    (tmp_path / "sessions").mkdir()
    file = tmp_path / "sessions" / (str(day) + ".json")
    file.write_text("initial")

    def get(endpoint, names, **args):
        start = datetime.fromisoformat(args["start"])
        assert start.time() == cal[start.date()][1]
        return {"trades": {"ABC": [trade(start, ["6"], 30 if start.date() == day else 10)]}}

    for market in (SimpleNamespace(get=get), None):
        assert closing_check(day, ["ABC"], segments, cal, market, tmp_path) == {"ABC": 172/110}
    file.write_text("changed")
    with pytest.raises(ValueError, match="mismatch"):
        closing_check(day, ["ABC"], segments, cal, None, tmp_path)
    assert closing_check(day, [], {}, {}, None, tmp_path) == {}
