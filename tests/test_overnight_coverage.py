from datetime import date, datetime, time, timedelta
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from src.session_research import __main__ as job, risk
from src.session_research.market import ET


DAY, NEXT = date(2026, 12, 14), date(2026, 12, 15)
CAL = {d: (time(9, 30), time(16)) for d in (DAY, NEXT)}
NOW = datetime.combine(NEXT, time(0, 45), ET)


def stamp(minutes):
    return (NOW - timedelta(minutes=minutes)).isoformat()


QUOTE = dict(t=stamp(15), bp=81, ap=93, bs=100, **{"as": 200})
TRADE = dict(t=stamp(20), p=97, s=100, c=["T"])
ODD = dict(TRADE, s=1, c=["T", "I"])


class Client:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def daily(self, symbols, *_):
        bar = dict(t=f"{DAY}T00:00:00-05:00", o=100, h=100, l=100, c=100, v=100)
        return {s: [bar] for s in symbols}

    def get(self, path, symbols, **params):
        self.calls.append((path, symbols, params))
        result = self.responses.get((path, params["feed"], params.get("page_token")), {})
        if isinstance(result, Exception):
            raise result
        return {path.split("/")[0]: {}, **result}


@pytest.fixture
def monitor(monkeypatch):
    def prepare(responses, symbols=("AAA",)):
        monkeypatch.setattr(risk, "exposure", lambda *_: (set(symbols), {"AAA": {"paper": 99}}, []))
        return Client({(path, feed, token[0] if token else None): value
                       for (path, feed, *token), value in responses.items()})
    return prepare


def test_trade_only_alerts_and_delayed_window_across_midnight(monitor, monkeypatch, tmp_path):
    client = monitor({
        ("trades/latest", "delayed_sip"): {"trades": {"AAA": ODD, "BBB": TRADE}},
        ("trades/latest", "overnight"): {"trades": {"AAA": dict(TRADE, t=stamp(36))}},
        ("quotes/latest", "delayed_sip"): {"quotes": {"AAA": QUOTE}},
        ("trades", "sip"): {"trades": {"AAA": [ODD]}, "next_page_token": "page2"},
        ("trades", "sip", "page2"): {"trades": {"DDD": [TRADE]}},
    }, ("AAA", "BBB", "CCC", "DDD"))
    monkeypatch.setattr(job, "Market", lambda: client)
    monkeypatch.setattr(job, "schedule", lambda *_: CAL)
    first = job.run("night", tmp_path, NOW)
    assert first["status"] == "partial" and first["fresh"] == 1
    assert first["quote_only_count"] == 1 and first["unobserved_count"] == 2
    assert first["alerts"] == first["new_alerts"] == ["BBB"]
    assert first["quote_only"] == ["AAA"] and first["new_unobserved"] == ["CCC", "DDD"]
    assert set(first["missing"]) == {"AAA", "CCC", "DDD"}
    assert "odd lot" in first["missing"]["AAA"][0] and "stale" in first["missing"]["AAA"][1]
    assert first["trade_window"] == {
        "start": stamp(35), "end": stamp(15),
        "groups": {"odd_lots_only": ["AAA"], "no_print_in_window": ["CCC"],
                   "other_prints_unresolved": ["DDD"]}}
    saved = json.loads(Path(first["path"]).read_bytes())
    assert set(saved["prices"]) == {"BBB"} and "reference_quotes" not in first
    ref = saved["reference_quotes"]["AAA"]
    assert ref["spread_bps"] > 1000 and not ref["indicative"] and ref["bid"] == 81
    assert "price" not in ref and "change" not in ref
    assert saved["trade_window"]["by_feed"]["sip"]["AAA"] == {"prints": 1, "odd_lots": 1}
    for path, syms, params in client.calls[1:]:
        assert "BBB" not in syms
        if path == "trades":
            assert params["start"] == stamp(35) and params["end"] == stamp(15)
    second = job.run("night", tmp_path, NOW + timedelta(seconds=1))
    assert not second["new_unobserved"] and not second["new_alerts"]


@pytest.mark.parametrize("invalid", [
    {"bp": 94}, {"ap": 0}, {"bp": True}, {"bs": 0}, {"as": None}, {"ap": float("inf")},
    {"t": stamp(-1)}, {"t": stamp(35.1)}, {"t": "naive"}, {"t": None},
])
def test_quote_rejection_and_indicative_fallback(monitor, invalid):
    client = monitor({
        ("quotes/latest", "delayed_sip"): {"quotes": {"AAA": {**QUOTE, **invalid}}},
        ("quotes/latest", "overnight"): {"quotes": {"AAA": dict(QUOTE, t=stamp(35))}},
    })
    data = risk.observe(None, NOW, CAL, client)
    assert data["reference_quotes"]["AAA"]["indicative"] is True
    assert data["quote_rejections"]["AAA"] and data["fresh"] == 0
    assert not data["alerts"] and data["status"] == "partial"


@pytest.mark.parametrize("failure", [
    HTTPError("hidden", 403, "sensitive detail", {}, None), TimeoutError("sensitive detail"),
    {"trades": {"ZZZ": []}}, {"trades": None}, {"trades": {"AAA": [dict(ODD, t=stamp(14))]}},
    {"trades": {"AAA": [dict(ODD, c="I")]}}, {"next_page_token": "repeat"},
])
def test_incomplete_tape_is_unknown_and_does_not_mask_price_errors(monitor, failure):
    client = monitor({
        ("trades/latest", "delayed_sip"): HTTPError("hidden", 401, "sensitive detail", {}, None),
        ("trades/latest", "overnight"): {"trades": {"AAA": dict(TRADE, t=stamp(-1))}},
        ("quotes/latest", "delayed_sip"): {"quotes": {"AAA": dict(QUOTE, bp=-1)}},
        ("trades", "boats"): failure, ("trades", "boats", "repeat"): failure,
    })
    data = risk.observe(None, NOW, CAL, client)
    assert data["trade_window"]["groups"] == {"unknown": ["AAA"]}
    assert data["unobserved"] == ["AAA"] and not data["reference_quotes"]
    assert "HTTP 401" in data["issues"][0] and "boats trade history" in data["issues"][1]
    assert "sensitive" not in json.dumps(data) and "future" in data["missing"]["AAA"][1]


def test_no_auxiliary_calls_when_trade_succeeds(monitor):
    client = monitor({("trades/latest", "delayed_sip"): {"trades": {"AAA": TRADE}}})
    result = risk.observe(None, NOW, CAL, client)
    assert result["status"] == "checked" and result["fresh"] == len(client.calls) == 1
    assert result["prices"]["AAA"]["short_put_at_or_below"] == ["paper"]
    assert not result["quote_only"] and not result["unobserved"]


def test_pre_market_does_not_accept_overnight_trade_or_quote(monitor):
    now = NOW.replace(hour=4, minute=5)
    night = (now - timedelta(minutes=10)).isoformat()
    client = monitor({
        ("trades/latest", "delayed_sip"): {"trades": {"AAA": dict(TRADE, t=night)}},
        ("quotes/latest", "delayed_sip"): {"quotes": {"AAA": dict(QUOTE, t=night)}},
    })
    result = risk.observe(None, now, CAL, client)
    assert result["unobserved"] == ["AAA"] and "wrong session" in result["missing"]["AAA"][0]
    assert "trade_window" not in result and len(client.calls) == 2
    assert all(params["feed"] == "delayed_sip" for _, _, params in client.calls)


@pytest.mark.parametrize("outage", [True, False])
def test_missing_reference_does_not_hide_valid_print_or_trigger_alert(monitor, outage):
    client = monitor({("trades/latest", "delayed_sip"): {"trades": {"AAA": TRADE}}})

    def daily(*_):
        if outage:
            raise HTTPError("hidden", 403, "sensitive", {}, None)
        return {"AAA": []}

    client.daily = daily
    result = risk.observe(None, NOW, CAL, client)
    assert result["status"] == "partial" and not result["prices"] and not result["alerts"]
    assert not result["unobserved"] and not result["quote_only"] and len(client.calls) == 1
    assert result["trades_without_reference"]["AAA"]["price"] == 97 and "AAA" in result["missing"]
    assert "previous close" in result["issues"][0] and "sensitive" not in json.dumps(result)
    assert ("HTTP 403" in result["issues"][0]) is outage


def test_history_page_cap_and_early_session_unknown(monitor):
    client = monitor({("trades", "sip", str(i) if i else None): {"next_page_token": str(i + 1)}
                      for i in range(4)})
    result = risk.observe(None, NOW, CAL, client)
    assert result["trade_window"]["groups"] == {"unknown": ["AAA"]}
    assert "incomplete tape" in result["issues"][0]
    early = monitor({})
    result = risk.observe(None, datetime.combine(DAY, time(21, 10), ET), CAL, early)
    assert result["trade_window"]["groups"] == {"unknown": ["AAA"]}
    assert result["trade_window"]["start"] is result["trade_window"]["end"] is None
    assert all(path != "trades" for path, _, _ in early.calls)
