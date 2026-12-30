from datetime import date, datetime, time, timedelta
import json
from types import SimpleNamespace

import pytest

from src.session_research.auction import closing_check, closing_prints, ratio_check
from src.session_research.market import ET


CLOSE = datetime(2026, 11, 27, 13, tzinfo=ET)
ROW = {"relative_regular": 1.42, "regular": {"volume": 142}}


def trade(when, codes, size=30):
    return dict(c=codes, s=size, p=100.0, t=when.isoformat(), x="Q", z="C")


def test_cross_and_continuous_volume_use_matched_denominators():
    prior = dict(volume=10, exchange="N", tape="A")
    prints = [[prior]] * 20 + [[dict(prior, volume=30)]]
    assert ratio_check(ROW, prints) == pytest.approx(172/110)
    assert ratio_check(ROW, prints[:20]) is None
    assert ratio_check(ROW, prints[:20] + [[]]) is None
    assert ratio_check(ROW, prints[:20] + [prints[-1] * 2]) is None
    assert ratio_check(dict(ROW, relative_regular=None), prints) is None


@pytest.mark.parametrize("tape,primary,other", [("A", "N", "T"), ("C", "Q", "P")])
def test_primary_cross_on_both_sides_of_the_ratio(tape, primary, other):
    cross = dict(volume=10, tape=tape, exchange=primary)
    secondary = dict(volume=10000, tape=tape, exchange=other)
    prints = [[cross]] * 15 + [[secondary, cross]] * 5 + [[dict(cross, volume=30), secondary]]
    assert ratio_check(ROW, prints) == pytest.approx(172/110)
    assert ratio_check(ROW, [list(reversed(x)) for x in prints]) == pytest.approx(172/110)


@pytest.mark.parametrize("problem", [
    [],
    [{"tape": "A", "exchange": "T"}],  # secondary only
    [{"tape": "A", "exchange": "N"}] * 2,  # two primary candidates
    [{"tape": "C", "exchange": "Q"}],  # listing switched mid-window
    [{"tape": "A", "exchange": "N"}, {"tape": "C", "exchange": "Q"}],
    [{"tape": "A", "exchange": "N"}, {"exchange": "T"}],
    [{"tape": "A", "exchange": ""}],
    [{"tape": "A", "exchange": ["N"]}],
    [{"tape": ["A"], "exchange": "N"}],
])
def test_ambiguous_or_invalid_day_does_not_supply_a_cross(problem):
    history = [[dict(volume=10, tape="A", exchange="N")]] * 20
    assert ratio_check(ROW, history + [[dict(x, volume=40) for x in problem]]) is None


@pytest.mark.parametrize("info", [
    {"exchange": "N"},  # legacy archive, no listing evidence
    {"exchange": "P", "tape": "B"},
    {"exchange": "Q", "tape": "O"},
    {"exchange": "N", "tape": "n/a"},
])
def test_no_assumption_from_consistent_but_unverified_venue(info):
    assert ratio_check(ROW, [[dict(info, volume=100)]] * 21) is None


@pytest.mark.parametrize("codes", ["6", [6], ["66"], ["6", None]])
def test_malformed_conditions_do_not_qualify(codes):
    market = SimpleNamespace(get=lambda *a, **k: dict(trades={"ABC": [trade(CLOSE, codes)]}))
    with pytest.raises(ValueError, match="conditions"):
        closing_prints(market, ["ABC"], CLOSE)


def test_cross_not_counted_twice_with_extended_or_official_message():
    pages = iter([dict(trades={"ABC": [trade(CLOSE, ["T"]), trade(CLOSE, ["M", "6"])]}, next_page_token="p"),
                  dict(trades={"ABC": [trade(CLOSE, ["@", "6", "X"])]})])
    m = SimpleNamespace(get=lambda *a, **k: next(pages))
    result = closing_prints(m, ["ABC", "DEF"], CLOSE)
    assert result["DEF"] == [] and len(result["ABC"]) == 1
    assert result["ABC"][0]["volume"] == 30
    assert result["ABC"][0]["tape"] == "C"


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
        first = trade(start, ["6"], 30 if start.date() == day else 10)
        return {"trades": {"ABC": [dict(first, x="P", s=40), first],
                           "DEF": [dict(first, x="T", z="A")]}}

    segments["stocks"]["DEF"] = ROW
    for market in (SimpleNamespace(get=get), None):
        assert closing_check(day, ["ABC", "DEF"], segments, cal, market, tmp_path) == {
            "ABC": 172/110, "DEF": None}
    saved = tmp_path / "closing_prints" / file.name
    original = saved.read_bytes()
    data = json.loads(original)
    assert [x["exchange"] for x in data["sessions"][str(day)]["ABC"]] == ["P", "Q"]
    for key, bad in (("time", CLOSE.replace(hour=16).isoformat()), ("volume", 1.5), ("price", 0)):
        changed = json.loads(original)
        changed["sessions"][str(day)]["ABC"][1][key] = bad
        saved.write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            closing_check(day, ["ABC", "DEF"], segments, cal, None, tmp_path)
    saved.write_bytes(original)
    file.write_text("changed")
    with pytest.raises(ValueError, match="mismatch"):
        closing_check(day, ["ABC", "DEF"], segments, cal, None, tmp_path)
    assert closing_check(day, [], {}, {}, None, tmp_path) == {}
