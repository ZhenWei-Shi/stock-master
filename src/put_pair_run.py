"""Entry point for the read-only, prospective put spread comparison."""
import argparse
import json
import zlib
from contextlib import closing
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from . import put_pair as pair
from .put_pair_feed import Feed, timestamp, underlying_panel
from .options_auto import SCAN_UNIVERSE

ET = ZoneInfo("America/New_York")
SLOTS = ("09:45", "10:30", "11:05", "11:35", "12:05", "12:35", "13:05", "13:35",
         "14:10", "14:35", "15:05", "15:30")


def now_et():
    return datetime.now(ET)


def active_slot(now):
    if now.weekday() < 5:
        for slot in SLOTS:
            start = datetime.combine(now.date(), time.fromisoformat(slot), ET)
            if start <= now < start + timedelta(minutes=5):
                return slot
    return None


def market_window(feed, now, slot):
    clock = feed.clock()
    stamp = timestamp(clock["timestamp"]).astimezone(ET)
    if stamp.date() != now.date() or abs((stamp - now).total_seconds()) > 90:
        raise ValueError("stale exchange clock")
    if clock.get("is_open") is True:
        cutoff = timestamp(clock["next_close"]).astimezone(ET)
        if cutoff.date() != now.date() or cutoff <= now:
            raise ValueError("inconsistent exchange close")
        return cutoff, None
    if clock.get("is_open") is not False:
        raise ValueError("unknown market status")
    if slot == "13:05":
        sessions = feed.calendar(now.date())
        if len(sessions) == 1 and sessions[0]["date"] == str(now.date()) and sessions[0]["close"] == "13:00":
            close = datetime.combine(now.date(), time(13), ET)
            return close + timedelta(minutes=15), close
    return None, None


def observe(db, feed, clock=now_et):
    start = clock()
    slot = active_slot(start)
    if slot is None:
        return {"status": "outside_window"}
    with closing(pair.connect(db)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        day = str(start.date())
        if day < con.execute("SELECT start FROM config").fetchone()[0]:
            return {"status": "before_start"}
        args = (day, slot)
        if con.execute("SELECT 1 FROM observations WHERE day=? AND slot=?", args).fetchone():
            return {"status": "already_recorded", "day": day, "slot": slot}
        inputs = {"quotes": {}, "chains": {}, "errors": {}}
        symbol_set = set()
        for row in con.execute("SELECT position FROM arms WHERE position IS NOT NULL"):
            pos = json.loads(row[0])
            symbol_set.update((pos["short_sym"], pos["long_sym"]))
        try:
            cutoff, late_start = market_window(feed, start, slot)
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
            cutoff, late_start = None, None
            inputs["errors"]["session"] = str(exc)
        if cutoff:
            if symbol_set:
                try:
                    inputs["quotes"] = feed.quotes(symbol_set)
                except (ValueError, RuntimeError, OSError, KeyError) as exc:
                    inputs["errors"]["quotes"] = str(exc)
            if slot == "10:30":
                try:
                    inputs["panel"] = underlying_panel(start.date())
                    if inputs["panel"]["^VIX"][0] <= pair.VIX_MAX:
                        for symbol in SCAN_UNIVERSE:
                            inputs["chains"][symbol] = feed.chain(symbol, inputs["panel"][symbol][0], start.date())
                except (ValueError, RuntimeError, OSError, KeyError, IndexError) as exc:
                    inputs["errors"]["entry"] = str(exc)
        end = clock()
        if not cutoff and not inputs["errors"]:
            payload = {"closed_session": True}
        else:
            if not cutoff or end >= cutoff or end.date() != start.date() or active_slot(end) != slot:
                inputs["errors"]["window"] = "session/window unavailable before decision"
                inputs["errors"]["entry"] = "no entry without valid window"
                inputs["quotes"].clear()
            elif late_start:
                inputs["quotes"] = {k: v for k, v in inputs["quotes"].items()
                                    if v.get("latestQuote", {}).get("t")
                                    and timestamp(v["latestQuote"]["t"]) > late_start}
            payload = pair.apply(con, slot, end, inputs)
        con.execute("INSERT INTO inputs VALUES(?,?,?)",
                    (*args, zlib.compress(json.dumps(inputs, allow_nan=False).encode(), level=4)))
        con.execute("INSERT INTO observations VALUES(?,?,?,?)", (*args, end.isoformat(),
                    json.dumps(payload, ensure_ascii=False, allow_nan=False)))
        return {"status": "partial" if payload.get("gaps") else "recorded",
                "day": day, "slot": slot, "result": payload}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("init", "observe", "status", "probe"))
    p.add_argument("--db", required=True, type=Path)
    p.add_argument("--start", type=date.fromisoformat)
    p.add_argument("--as-of", type=date.fromisoformat)
    args = p.parse_args()
    if args.action == "init":
        if not args.start or args.start < now_et().date():
            p.error("new experiments require a prospective start date")
        pair.initialize(args.db, args.start)
        out = {"initialized": True, "start": str(args.start)}
    elif args.action == "status":
        with closing(pair.connect(args.db, readonly=True)) as con:
            out = pair.summary(con, args.as_of)
    elif args.action == "probe":
        # Authenticate to the exchange clock and option feed without writing an observation.
        feed = Feed()
        clock = feed.clock()
        snap = feed._snapshots("/TLT", {"expiration_date_gte": str(now_et().date()),
                                       "expiration_date_lte": str(now_et().date() + timedelta(days=12)),
                                       "type": "put"})
        if type(clock.get("is_open")) is not bool or not snap:
            raise ValueError("missing exchange clock or TLT option data")
        out = {"probe": "ok", "market_open": clock["is_open"], "clock": clock["timestamp"],
               "tlt_contracts": len(snap), "feed": "indicative", "writes": 0}
    else:
        out = observe(args.db, Feed())
    print(json.dumps(out, ensure_ascii=True, allow_nan=False))
    return 2 if out.get("status") == "partial" else 0


if __name__ == "__main__":
    raise SystemExit(main())
