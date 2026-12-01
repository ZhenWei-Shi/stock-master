from datetime import date, datetime, timedelta
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from src import market_session as ms
from src import momentum_book as mb
from src import options_auto as oa
from src import options_shadow as sh


def test_regular_session_expires_at_half_day_close(monkeypatch):
    now = ms.ET.localize(datetime(2026, 11, 27, 12, 59))
    close = now + timedelta(minutes=1)
    monkeypatch.setattr(ms, "utc_now", lambda: now)
    clock = NS(is_open=True, next_close=close, timestamp=now)
    client = NS(get_clock=lambda: clock)
    session = ms.regular_session(client, now.date())
    assert session.active
    assert not ms.regular_session(client, date(2026, 11, 26)).active
    for invalid in (now - timedelta(minutes=3), now.replace(tzinfo=None), None):
        clock.timestamp = invalid
        assert not ms.regular_session(client).active
    clock.timestamp = now
    clock.next_close += timedelta(days=3)
    assert not ms.regular_session(client).active
    now = close
    assert not session.active


@pytest.mark.parametrize("flag", [False, "false", None])
def test_closed_clock_skips_orders_quotes_and_book_writes(flag, monkeypatch):
    client = Mock(spec=["get_clock"])
    client.get_clock.return_value = NS(is_open=flag)
    monkeypatch.setattr(oa, "_load", lambda: pytest.fail("unexpected ledger access"))
    monkeypatch.setattr(oa, "_save", lambda *a: pytest.fail("unexpected ledger write"))
    for entry in (oa.run, oa.guard, oa.reprice):
        assert entry(client=client)["msgs"] == []
    from src import paper_trading
    monkeypatch.setattr(paper_trading, "list_positions", lambda _: {"account": {"initial_value": 100}})
    assert "跳过" in mb.sync_alpaca(client=client)[0]
    client.get_clock.side_effect = TimeoutError()
    assert "读取失败" in oa.run(client=client)["status"]


def test_shadow_excludes_holiday_without_rewriting_source(tmp_path):
    path = str(tmp_path / "shadow.json")
    holiday = dict(id=43, opened="2026-11-26", status="open", arm="scan", underlying="TLT", credit=.12)
    sh._save([holiday], path)
    assert not sh.has_open(path)
    assert sh.check_all(None, date(2026, 11, 30), path) == []
    assert sh.arm_stats([holiday], "scan") == {"n": 0, "open": 0}
    assert sh.arm_stats([dict(holiday, status="closed")], "scan")["n"] == 0
    assert not sh.calibration([holiday], [dict(holiday, submitted=holiday["opened"])])
    assert "排除休市日开仓样本1笔" in sh.summarize(path)
    assert sh._load(path) == [holiday]


def test_uncertain_fractional_execution_never_retries_whole_shares(open_session):
    client = Mock(spec=["submit_order"])
    client.submit_order.side_effect = TimeoutError("unknown submission result")
    assert "失败" in mb._alpaca_buy(client, "A", 3.8, open_session)
    client.submit_order.assert_called_once()


@pytest.mark.parametrize("status,order_key", [("open", "tp_order_id"), ("pending_close", "close_order_id")])
def test_fill_discovered_after_weekend_keeps_broker_date(status, order_key):
    trade = dict(status=status, underlying="TLT", arm="scan", expiry="2026-12-31", credit=.10,
                 short_strike=80, long_strike=79, qty=1, close_reason="test", **{order_key: "id"})
    filled = ms.ET.localize(datetime(2026, 11, 27, 12, 59))
    client = NS(get_order_by_id=lambda _: NS(status="filled", filled_at=filled, filled_avg_price=.05))
    oa._sync_orders(client, [trade], date(2026, 11, 30))
    assert trade["closed"] == "2026-11-27"


def test_early_close_guard_checks_calendar_and_both_leg_quotes(monkeypatch):
    early = ms.ET.localize(datetime(2026, 11, 27, 13))
    now = early + timedelta(minutes=5)
    clock = NS(timestamp=now, is_open=False, next_close=now+timedelta(days=3))
    period = NS(date=early.date(), close=early.replace(tzinfo=None))
    client = NS(get_clock=lambda: clock, get_calendar=lambda _: [period])
    monkeypatch.setattr(ms, "utc_now", lambda: now)
    assert not ms.regular_session(client).active
    tail = ms.regular_session(client, now.date(), option_guard=True)
    assert tail.active and tail.close == early + timedelta(minutes=15)
    trade = dict(underlying="TLT", short_sym="TLT261231P00080000", long_sym="TLT261231P00079000")
    q = {trade[k]: dict(quote_at=now, bid=1., ask=1.1) for k in ("short_sym", "long_sym")}
    assert tail.permits_spread(trade, q)
    assert not tail.permits_spread(dict(trade, underlying="XYZ"), q)
    assert not tail.permits_spread(dict(trade, long_sym="XYZ261231P00079000"), q)
    for stamp in (early, now-timedelta(seconds=91), now+timedelta(seconds=1), None):
        q[trade["long_sym"]]["quote_at"] = stamp
        assert not tail.permits_spread(trade, q)
    period.close += timedelta(hours=3)
    assert not ms.regular_session(client, now.date(), option_guard=True).active
    client.get_calendar = lambda _: []
    assert not ms.regular_session(client, now.date(), option_guard=True).active
    now = early + timedelta(minutes=15)
    assert not tail.active
    assert not ms.regular_session(client, now.date(), option_guard=True).active
