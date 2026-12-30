"""Close-only reconciliation for zero-fill DAY spreads. Paper GETs only.

The scheduler already owns the 16:10 watch window. Inspect only today's
pending entries, without invoking the regular session's trading routines.
Order status and leg fields: https://docs.alpaca.markets/us/docs/orders-at-alpaca
"""
import hashlib
import json
import os
import re
from datetime import date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID
from zoneinfo import ZoneInfo


ET = ZoneInfo("America/New_York")
PAPER = "https://paper-api.alpaca.markets/v2"


def _identifier(value):
    try:
        identity = UUID(str(value))
    except ValueError:
        return None
    if not identity.int or str(identity) != str(value).lower():
        return None
    return identity


def account_fingerprint(value):
    identity = _identifier(value)
    if identity:
        return hashlib.sha256(f"{PAPER}/account/{identity}".encode()).hexdigest()
    return None


def _require(condition):
    if not condition:
        raise ValueError("incomplete or conflicting paper evidence")


def _number(value):
    amount = Decimal(str(value))
    _require(amount.is_finite())
    return amount


def _instant(value, day):
    # Alpaca returns RFC 3339 with up to nine decimals. Python 3.10 accepts
    # only three or six, so match newer datetime's microsecond truncation.
    parts = re.fullmatch(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?"
                         r"(Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)", value, flags=re.ASCII)
    _require(parts)
    seconds, fraction, offset = parts.groups()
    micros = ((fraction or "") + "000000")[:6]
    stamp = datetime.fromisoformat(seconds + "." + micros + offset.replace("Z", "+00:00"))
    _require(stamp.utcoffset() is not None and stamp.astimezone(ET).date() == day)
    return stamp.astimezone(ET)


def _window(now):
    _require(now.utcoffset() is not None)
    local = now.astimezone(ET)
    _require(local.weekday() < 5 and time(16, 10) <= local.time() < time(16, 25))
    return local


def _session(calendar, day):
    _require(isinstance(calendar, list) and len(calendar) == 1)
    entry = calendar[0]
    _require(entry["date"] == day.isoformat() and entry["open"] == "09:30"
             and entry["close"] in ("13:00", "16:00"))
    return tuple(datetime.combine(day, time.fromisoformat(entry[k]), ET) for k in ("open", "close"))


def _contracts(trade, day):
    expiry = date.fromisoformat(trade["expiry"])
    short, long = _number(trade["short_strike"]), _number(trade["long_strike"])
    _require(expiry > day and short > long > 0 and short - long == _number(trade["width"]))
    symbols = {}
    for side, field in (("sell", "short"), ("buy", "long")):
        strike = _number(trade[field + "_strike"]) * 1000
        _require(strike == int(strike))
        symbol = f"{trade['underlying']}{expiry:%y%m%d}P{int(strike):08d}"
        _require(symbol == trade[field + "_sym"])
        symbols[symbol] = side
    return symbols


def _chain(trade):
    credit = _number(trade["planned_credit"])
    chain = []
    for change in trade.get("reprices", []):
        _require(credit == _number(change["from"]) > _number(change["to"]) > 0)
        chain.append((change["old_order"], credit, "canceled"))
        credit = _number(change["to"])
    _require(credit == _number(trade["limit_credit"]) > 0)
    chain.append((trade["open_order_id"], credit, "expired"))
    return chain


def _terminal(order, qty, status, now):
    _require(order["status"] == status and order["type"] == "limit" and order["time_in_force"] == "day")
    _require(order["order_class"] == "mleg" and order["extended_hours"] is False)
    _require(_number(order["qty"]) == qty and _number(order["filled_qty"]) == 0)
    _require(all(order[k] is None for k in (
        "filled_at", "filled_avg_price", "failed_at", "replaced_by", "replaces", "replaced_at"
    )))
    other = "expired_at" if status == "canceled" else "canceled_at"
    _require(order[other] is None)
    start = _instant(order["submitted_at"], now.date())
    end = _instant(order[status + "_at"], now.date())
    _require(start <= end <= now)
    return start, end


def _touches(order, contracts):
    if order.get("order_class") == "mleg":
        _require(isinstance(order.get("legs"), list) and len(order["legs"]) >= 2)
        _require(all(leg["symbol"] for leg in order["legs"]))
        return any(leg["symbol"] in contracts for leg in order["legs"])
    _require(bool(order["symbol"]) and not order.get("legs"))
    return order["symbol"] in contracts


def _verify(trade, snapshot, now):
    _require(not any(k in trade for k in ("credit", "opened", "closed", "exit_debit", "pnl", "expiry_check")))
    qty = _number(trade["qty"])
    _require(qty > 0 and qty == int(qty))
    acc = snapshot["account"]
    pin = account_fingerprint(acc["id"])
    _require(pin and trade["paper_account_sha256"] == pin and acc["status"] == "ACTIVE"
             and acc["currency"] == "USD" and acc["account_blocked"] is False and acc["trading_blocked"] is False)
    contracts = _contracts(trade, now.date())
    opened, closed = _session(snapshot["calendar"], now.date())
    _require(all(p["symbol"] and p["symbol"] not in contracts for p in snapshot["positions"]))
    chain = _chain(trade)
    ids = {row[0] for row in chain}
    _require(not any(o["id"] in ids or _touches(o, contracts) for o in snapshot["open_orders"]))
    related = [o for o in snapshot["orders"] if _touches(o, contracts)]
    orders = {o["id"]: o for o in related}
    _require(len(chain) == len(related) == len(orders) and ids == set(orders))
    seen = set()
    last_end = None
    for oid, credit, status in chain:
        order = orders[oid]
        _require(_number(order["limit_price"]) == -credit)
        start, end = _terminal(order, qty, status, now)
        _require(opened <= start < closed)
        if status == "expired":
            _require(closed <= end)
        _require(last_end is None or last_end <= start)
        last_end = end
        legs = order["legs"]
        _require(len(legs) == 2 and {leg["symbol"] for leg in legs} == set(contracts))
        for item in [order, *legs]:
            key = _identifier(item["id"])
            _require(key and key not in seen)
            seen.add(key)
            if "account_id" in item:
                _require(account_fingerprint(item["account_id"]) == pin)
        for leg in legs:
            side = contracts[leg["symbol"]]
            _require(leg["asset_class"] == "us_option" and _number(leg["ratio_qty"]) == 1
                     and leg["side"] == side and leg["position_intent"] == side + "_to_open")
            leg_start, leg_end = _terminal(leg, qty, status, now)
            _require(opened <= leg_start < closed and (status != "expired" or closed <= leg_end))
            _require(abs(start - leg_start) < timedelta(minutes=1) and abs(end - leg_end) < timedelta(minutes=1))
    _require(abs(start - _instant(trade["last_submit_at"], now.date())) <= timedelta(minutes=1))
    return {"checked_at": now.isoformat(), "expired_at": last_end.isoformat(),
            "verified_orders": len(chain), "filled_qty": 0}


def _read_paper(day):
    import requests
    with requests.Session() as session:
        session.trust_env = False
        session.headers.update({"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
                                "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]})

        def read(resource, **params):
            r = session.get(PAPER + resource, params=params, allow_redirects=False, timeout=5)
            _require(r.status_code == 200)
            return r.json()

        since = datetime.combine(day, time.min, ET).isoformat()
        calendar = read("/calendar", start=day.isoformat(), end=day.isoformat())
        _session(calendar, day)  # The scheduler itself only filters weekends.
        return dict(calendar=calendar, account=read("/account"), positions=read("/positions"),
                    orders=read("/orders", status="all", after=since, limit=500, nested="true"),
                    open_orders=read("/orders", status="open", limit=500, nested="true"),
                    clock=read("/clock"))


def _publish(path, original, rows, day, clock):
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
            tmp = Path(f.name)
            json.dump(rows, f, ensure_ascii=False, indent=1, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        _require(_window(clock()).date() == day and not path.is_symlink()
                 and not path.with_name(path.name + ".tmp").exists() and path.read_bytes() == original)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def reconcile(path, *, mode, dry_run, reader=_read_paper, clock=lambda: datetime.now(ET)):
    """Return (synchronized, unresolved). A read failure cannot change the ledger."""
    if mode != "paper" or dry_run is not False:
        return 0, 0
    path = Path(path)
    now = _window(clock())
    day = now.date()
    if not path.exists():
        return 0, 0
    _require(not path.is_symlink())
    original = path.read_bytes()
    rows = json.loads(original)
    _require(isinstance(rows, list) and len({t["id"] for t in rows}) == len(rows))
    pending = [t for t in rows if t["status"] == "pending_open" and t["submitted"] == day.isoformat()]
    if not pending:
        return 0, 0
    if not any(t.get("paper_account_sha256") for t in pending):
        return 0, len(pending)
    snapshot = reader(day)
    now = _window(clock())
    stamp = _instant(snapshot["clock"]["timestamp"], day)
    _require(now.date() == day and snapshot["clock"]["is_open"] is False and
             abs(now - stamp) < timedelta(seconds=60))
    for name in ("orders", "open_orders", "positions"):
        _require(type(snapshot[name]) is list and len(snapshot[name]) < 500)
    updated = 0
    for trade in pending:
        try:
            ids = {oid for oid, _, _ in _chain(trade)}
            for other in rows:
                if other is not trade:
                    _require(other.get("open_order_id") not in ids and
                             all(c["old_order"] not in ids for c in other.get("reprices", [])))
            proof = _verify(trade, snapshot, stamp)
        except (ValueError, KeyError, TypeError, InvalidOperation, AttributeError):
            continue
        trade.update(status="not_filled", expiry_check=proof)
        updated += 1
    if updated:
        _publish(path, original, rows, day, clock)
    return updated, len(pending) - updated
