"""Synthetic paper snapshots. Never run a broker or write the configured ledger."""
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest

from src import options_auto as auto
from src import options_expiry as expiry


NOW = datetime(2026, 9, 30, 16, 10, tzinfo=expiry.ET)
DAY = NOW.date().isoformat()
ACCOUNT = str(uuid4())


@pytest.mark.parametrize("suffix", ["Z", "+00:00", "-04:00"])
@pytest.mark.parametrize("digits", range(10))
def test_paper_timestamps_keep_zone_and_truncate_to_microseconds(suffix, digits):
    fraction = "123456789"[:digits]
    part = "." + fraction if digits else ""
    hour = 16 if suffix == "-04:00" else 20
    stamp = expiry._instant(f"{DAY}T{hour}:10:00{part}{suffix}", NOW.date())
    assert stamp == NOW.replace(microsecond=int(fraction.ljust(6, "0")[:6]))


@pytest.mark.parametrize("suffix", ["", ".123", ".Z", ".1234567890Z", ".1Zjunk", ".1+00:65", "Z-04:00"])
def test_reject_invalid_paper_times(suffix):
    with pytest.raises(ValueError):
        expiry._instant(f"{DAY}T20:10:00{suffix}", NOW.date())


def order(trade, credit, status, start, end):
    base = dict(type="limit", status=status, time_in_force="day", qty="1", filled_qty="0",
                order_class="mleg", extended_hours=False,
                filled_at=None, filled_avg_price=None, failed_at=None, canceled_at=None,
                expired_at=None, replaced_at=None, replaces=None, replaced_by=None,
                submitted_at=f"{DAY}T{start}-04:00")
    base[status + "_at"] = f"{DAY}T{end}-04:00"
    legs = [dict(base, id=str(uuid4()), symbol=trade[name], asset_class="us_option",
                 side=side, ratio_qty="1", position_intent=side + "_to_open")
            for name, side in (("short_sym", "sell"), ("long_sym", "buy"))]
    return dict(base, id=str(uuid4()), limit_price=credit, legs=legs)


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "book.json"
    trade = dict(id=1, status="pending_open", submitted=DAY, arm="control", underlying="SPY",
                 short_sym="SPY261104P00598000", long_sym="SPY261104P00596000",
                 short_strike=598, long_strike=596, width=2, qty=1, expiry="2026-11-04",
                 planned_credit=0.35, limit_credit=0.33, last_submit_at=f"{DAY}T11:05:00-04:00",
                 paper_account_sha256=expiry.account_fingerprint(ACCOUNT))
    canceled = order(trade, "-0.35", "canceled", "10:30:04", "11:05:01")
    expired = order(trade, "-0.33", "expired", "11:05:02", "16:00:13")
    trade.update(open_order_id=expired["id"],
                 reprices=[{"old_order": canceled["id"], "from": 0.35, "to": 0.33}])
    snap = dict(calendar=[{"date": DAY, "open": "09:30", "close": "16:00"}],
                account=dict(id=ACCOUNT, currency="USD", status="ACTIVE",
                             account_blocked=False, trading_blocked=False),
                clock=dict(timestamp=NOW.isoformat(), is_open=False),
                positions=[{"symbol": "AAPL"}], open_orders=[], orders=[expired, canceled])
    return path, trade, snap


def run(sample):
    path, trade, snap = sample
    path.write_text(json.dumps([trade]), encoding="utf-8")
    before = path.read_bytes()
    result = expiry.reconcile(path, mode="paper", dry_run=False, reader=lambda day: snap, clock=lambda: NOW)
    if not result[0]:
        assert path.read_bytes() == before
    return result


def test_new_submission_binds_the_same_account_without_exposing_it(monkeypatch, sample):
    _, trade, _ = sample
    rows = []
    monkeypatch.setattr(auto, "_submit_mleg", lambda *a: SimpleNamespace(id=trade["open_order_id"]))
    plan = dict(trade, credit=0.35, short_delta=-0.2, dte=35, max_loss=165,
                expiry=datetime.fromisoformat(trade["expiry"]).date())
    auto._open(None, rows, dict(underlying="SPY", plan=plan, spot=630, rv20=0.2, iv=0.25,
                               iv_rv=1.25, above_ma200=True), "control", 15, 2000, NOW.date(),
               account=SimpleNamespace(id=ACCOUNT))
    assert rows[0]["paper_account_sha256"] == trade["paper_account_sha256"]
    assert ACCOUNT not in json.dumps(rows)


def test_expired_and_canceled_chain_once(sample):
    path, original, _ = sample
    assert run(sample) == (1, 0)
    before = path.read_bytes()
    row, = json.loads(before)
    proof = row.pop("expiry_check")
    assert proof["verified_orders"] == 2 and proof["filled_qty"] == 0
    assert row == dict(original, status="not_filled")
    assert expiry.reconcile(path, mode="paper", dry_run=False, reader=lambda day: pytest.fail("duplicate read"),
                            clock=lambda: NOW) == (0, 0)
    assert path.read_bytes() == before


def test_close_reconciliation_with_nanosecond_clock_and_legs(sample):
    path, _, snap = sample
    snap["clock"]["timestamp"] = f"{DAY}T16:10:00.12345678-04:00"
    final = snap["orders"][0]
    for item in [final, *final["legs"]]:
        item["submitted_at"] = f"{DAY}T15:05:02.5Z"
        item["expired_at"] = f"{DAY}T20:00:13.071981999Z"
    assert run(sample) == (1, 0)
    proof = json.loads(path.read_bytes())[0]["expiry_check"]
    assert proof["expired_at"] == f"{DAY}T16:00:13.071981-04:00"


def test_single_attempt_and_get_only(monkeypatch, sample):
    import requests
    path, trade, snap = sample
    trade.pop("reprices")
    trade["planned_credit"] = trade["limit_credit"]
    snap["orders"].pop()
    calls = []

    def request(self, method, url, **kw):
        assert method == "GET" and url.startswith(expiry.PAPER + "/")
        assert kw["allow_redirects"] is False and kw["timeout"] == 5
        field = url.split("/")[-1]
        if field == "orders":
            assert kw["params"]["nested"] == "true"
            if kw["params"]["status"] == "open":
                field = "open_orders"
            else:
                assert kw["params"]["after"] == DAY + "T00:00:00-04:00"
        calls.append(field)
        return SimpleNamespace(status_code=200, json=lambda: snap[field])

    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setenv("ALPACA_API_KEY", "synthetic")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "synthetic")
    path.write_text(json.dumps([trade]), encoding="utf-8")
    assert expiry.reconcile(path, mode="paper", dry_run=False, clock=lambda: NOW) == (1, 0)
    assert calls == ["calendar", "account", "positions", "orders", "open_orders", "clock"]
    assert json.loads(path.read_bytes())[0]["expiry_check"]["verified_orders"] == 1


@pytest.mark.parametrize("which", ["final", "previous", "short", "long"])
@pytest.mark.parametrize("change", [
    {"filled_qty": "1"}, {"filled_qty": None}, {"filled_qty": "NaN"}, {"filled_at": DAY},
    {"filled_avg_price": "0.01"}, {"status": "pending_cancel"}, {"status": "filled"},
    {"replaces": "old"}, {"replaced_by": "other"}, {"status": "partially_filled"},
    {"time_in_force": "gtc"}, {"id": None}, {"account_id": str(uuid4())},
    {"qty": "2"}, {"submitted_at": "2026-09-29T11:00:00Z"}, {"extended_hours": True},
])
def test_reject_conflicting_order_or_leg(sample, which, change):
    _, _, snap = sample
    final, previous = snap["orders"]
    target = {"final": final, "previous": previous, "short": final["legs"][0],
              "long": previous["legs"][1]}[which]
    target.update(change)
    assert run(sample) == (0, 1)


@pytest.mark.parametrize("damage", [
    lambda t, s: t.pop("paper_account_sha256"),
    lambda t, s: s["calendar"].clear(),
    lambda t, s: s["calendar"][0].update(date="2026-09-29"),
    lambda t, s: s["orders"][0].update(expired_at=f"{DAY}T15:59:59-04:00"),
    lambda t, s: s["account"].update(id=str(uuid4())),
    lambda t, s: s["positions"].append({"symbol": t["short_sym"]}),
    lambda t, s: s["open_orders"].append({"id": "unknown", "symbol": t["long_sym"]}),
    lambda t, s: s["open_orders"].append({"id": t["open_order_id"], "symbol": "AAPL"}),
    lambda t, s: s["open_orders"].append({"id": "unknown", "order_class": "mleg", "legs": None}),
    lambda t, s: s["orders"].pop(),
    lambda t, s: s["orders"].append(s["orders"][0]),
    lambda t, s: s["orders"][0]["legs"].pop(),
    lambda t, s: s["orders"][0]["legs"][0].update(position_intent="sell_to_close"),
    lambda t, s: s["orders"][1]["legs"][0].update(side="buy"),
    lambda t, s: s["orders"][1]["legs"][0].update(ratio_qty="2"),
    lambda t, s: s["orders"][1]["legs"][1].update(symbol="SPY261104P00595000"),
    lambda t, s: s["orders"][1].update(limit_price="-0.25"),
    lambda t, s: s["orders"][1].update(canceled_at=f"{DAY}T11:06:00-04:00"),
    lambda t, s: t.update(open_order_id=str(uuid4())),
    lambda t, s: t.update(expiry="2026-11-05"),
    lambda t, s: t.update(width=1),
    lambda t, s: t.update(credit=0.33),
    lambda t, s: t["reprices"][0].update(to=0.30),
])
def test_uncertain_keeps_pending(sample, damage):
    _, trade, snap = sample
    damage(trade, snap)
    assert run(sample) == (0, 1)


def test_previous_day_no_backfill(sample):
    _, trade, _ = sample
    trade["submitted"] = "2026-09-29"
    assert run(sample) == (0, 0)


@pytest.mark.parametrize("offset", [-1, 900, 86400])
def test_strict_window_and_no_write_if_late(sample, offset):
    path, trade, snap = sample
    path.write_text(json.dumps([trade]), encoding="utf-8")
    before = path.read_bytes()
    times = iter([NOW, NOW, NOW + timedelta(seconds=offset)])
    with pytest.raises(ValueError):
        expiry.reconcile(path, mode="paper", dry_run=False, reader=lambda day: snap, clock=lambda: next(times))
    assert path.read_bytes() == before


@pytest.mark.parametrize("fault", ["open", "stale", "unavailable", "race", "writing", "truncated"])
def test_keep_original_on_failure(sample, fault):
    path, trade, snap = sample
    path.write_text(json.dumps([trade]), encoding="utf-8")
    before = path.read_bytes()

    def get(day):
        if fault == "open":
            snap["clock"]["is_open"] = True
        elif fault == "stale":
            snap["clock"]["timestamp"] = (NOW - timedelta(minutes=1)).isoformat()
        elif fault == "unavailable":
            raise TimeoutError()
        elif fault == "race":
            path.write_bytes(b"[]")
        elif fault == "writing":
            path.with_name(path.name + ".tmp").write_bytes(b"[]")
        else:
            snap["orders"] *= 250
        return snap

    with pytest.raises((ValueError, TimeoutError)):
        expiry.reconcile(path, mode="paper", dry_run=False, reader=get, clock=lambda: NOW)
    assert path.read_bytes() == (b"[]" if fault == "race" else before)


@pytest.mark.parametrize("mode,dry_run", [("real", False), (None, False), ("paper", True), ("paper", None)])
def test_disabled_even_before_reading_ledger(mode, dry_run):
    assert expiry.reconcile(None, mode=mode, dry_run=dry_run,
                            clock=lambda: pytest.fail("should skip")) == (0, 0)


def test_holiday_skips_all_account_and_order_reads(sample, monkeypatch):
    import requests
    path, trade, _ = sample
    path.write_text(json.dumps([trade]), encoding="utf-8")
    original = path.read_bytes()
    calls = []

    def request(self, method, url, **kwargs):
        calls.append((method, url, kwargs["params"]))
        return SimpleNamespace(status_code=200, json=lambda: [])

    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setenv("ALPACA_API_KEY", "synthetic")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "synthetic")
    with pytest.raises(ValueError):
        expiry.reconcile(path, mode="paper", dry_run=False, clock=lambda: NOW)
    assert calls == [("GET", expiry.PAPER + "/calendar", dict(start=DAY, end=DAY))]
    assert path.read_bytes() == original


def test_previous_attempt_referenced_elsewhere(sample):
    path, trade, snap = sample
    other = dict(id=2, status="closed", open_order_id=trade["reprices"][0]["old_order"])
    path.write_text(json.dumps([trade, other]), encoding="utf-8")
    original = path.read_bytes()
    assert expiry.reconcile(path, mode="paper", dry_run=False, reader=lambda day: snap, clock=lambda: NOW) == (0, 1)
    assert path.read_bytes() == original


@pytest.mark.parametrize("mode,weekday,enabled", [("paper", True, True), ("real", True, False),
                                                  ("paper", False, False)])
def test_scheduler_reuses_paper_watch_without_entering_trading(monkeypatch, mode, weekday, enabled):
    from src import options_watch, paper_trading, scheduler
    calls = []

    def stop(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(scheduler, "time", SimpleNamespace(sleep=stop))
    monkeypatch.setattr(scheduler, "is_market_day", lambda: weekday)
    monkeypatch.setattr(scheduler, "is_due", lambda now, h, m: (h, m) == (16, 10))
    monkeypatch.setattr(scheduler, "load_executed", lambda day: set())
    monkeypatch.setattr(scheduler, "save_executed", lambda *args: None)
    monkeypatch.setattr(paper_trading, "list_positions", lambda *args: {})
    monkeypatch.setattr(options_watch, "run_options_watch", lambda: [])
    monkeypatch.setattr(options_watch, "status_line", lambda: "")
    monkeypatch.setattr(auto, "run_in_subprocess", lambda **kw: pytest.fail("entered trading"))
    monkeypatch.setattr(expiry, "reconcile", lambda p, **kw: calls.append((p, kw)) or (0, 1))
    scheduler.run_scheduler([], 0, mode=mode, use_telegram=False)
    assert calls == ([(auto._FILE, {"mode": "paper", "dry_run": False})] if enabled else [])


@pytest.mark.parametrize("setting,banner", [(None, True), ("0", True), ("1", False)])
def test_maintenance_start_mutes_only_the_start_banner(monkeypatch, setting, banner):
    from src import paper_trading, scheduler
    sent = []

    def stop(*args):
        raise KeyboardInterrupt

    if setting is None:
        monkeypatch.delenv("STOCK_SCHEDULER_SILENT_START", raising=False)
    else:
        monkeypatch.setenv("STOCK_SCHEDULER_SILENT_START", setting)
    monkeypatch.setattr(scheduler, "time", SimpleNamespace(sleep=stop))
    monkeypatch.setattr(scheduler, "is_market_day", lambda: True)
    monkeypatch.setattr(scheduler, "is_due", lambda now, h, m: (h, m) == (16, 5))
    monkeypatch.setattr(scheduler, "load_executed", lambda day: set())
    monkeypatch.setattr(scheduler, "save_executed", lambda *args: None)
    monkeypatch.setattr(paper_trading, "list_positions", lambda *args: {})
    monkeypatch.setattr(scheduler, "send_telegram", sent.append)
    monkeypatch.setattr(scheduler, "report_cycle", lambda mode, notify: sent.append((mode, notify)))
    scheduler.run_scheduler([], 0, mode="paper", use_telegram=True)
    assert any("TradingAgent 启动" in msg for msg in sent if isinstance(msg, str)) is banner
    assert ("paper", True) in sent
    assert "已停止" in sent[-1]
