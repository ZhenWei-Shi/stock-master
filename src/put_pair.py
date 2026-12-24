"""Prospective matched scan vs fixed TLT experiment. Cash amounts use cents."""
import json
import sqlite3
from collections import Counter
from datetime import date

from .options_auto import (SCAN_UNIVERSE, OPT_MAX_LOSS_PCT, VIX_MAX, atm_iv, pick_expiry,
                           pick_spread, rank_scan, close_debit, exit_decision,
                           stop_breached, tp_limit)
from .put_pair_feed import quote_row

SEED = 200_000
LEG_FEE = 7
ARMS = ("scan", "fixed_tlt")
RULE = "put-pair-v1"


def initialize(path, start):
    if path.exists():
        raise FileExistsError("research ledger already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids overwriting or resetting an existing experiment.
    with path.open("xb"):
        pass
    with sqlite3.connect(path) as con:
        con.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE config(rule TEXT PRIMARY KEY, start TEXT NOT NULL, seed INTEGER, leg_fee INTEGER);
            CREATE TABLE arms(name TEXT PRIMARY KEY, cash INTEGER NOT NULL, position TEXT);
            CREATE TABLE observations(day TEXT, slot TEXT, observed TEXT, payload TEXT NOT NULL,
                                      PRIMARY KEY(day, slot));
            CREATE TABLE inputs(day TEXT, slot TEXT, compressed BLOB NOT NULL, PRIMARY KEY(day, slot));
        """)
        con.execute("INSERT INTO config VALUES(?,?,?,?)", (RULE, str(start), SEED, LEG_FEE))
        con.executemany("INSERT INTO arms VALUES(?,?,NULL)", [(arm, SEED) for arm in ARMS])


def connect(path, readonly=False):
    con = sqlite3.connect(path.resolve().as_uri() + ("?mode=ro" if readonly else "?mode=rw"),
                          uri=True, timeout=8)
    con.row_factory = sqlite3.Row
    row = con.execute("SELECT * FROM config").fetchone()
    if row is None or (row["rule"], row["seed"], row["leg_fee"]) != (RULE, SEED, LEG_FEE):
        con.close()
        raise ValueError("incompatible research ledger")
    return con


def candidates(panel, chains, now):
    day = now.date()
    items, gaps = [], {}
    for sym in SCAN_UNIVERSE:
        spot, rv = panel[sym]
        raw = chains.get(sym)
        if not raw or not rv:
            gaps[sym] = "missing chain or realized volatility"
            continue
        rows = []
        for code, snap in raw.items():
            if code[:-15] != sym:
                raise ValueError("wrong underlying in option chain")
            row = quote_row(code, snap, now)
            if row and row["bs"] > 0 and row["as"] > 0:
                rows.append(row)
        expiry = pick_expiry(rows, day)
        iv = atm_iv(rows, spot, expiry, day) if expiry else None
        if not iv:
            gaps[sym] = "no current usable chain or IV"
            continue
        items.append({"underlying": sym, "iv_rv": round(iv / rv, 2), "spot": spot, "rows": rows})
    return items, gaps


def ranked_plans(items, day, capital):
    result = []
    for item in items:
        plan = pick_spread(item["rows"], item["spot"], day, capital / 100, capital / 100)
        if plan["ok"]:
            quotes = {q["symbol"]: q for q in item["rows"]}
            short, long = quotes[plan["short_sym"]], quotes[plan["long_sym"]]
            # Include entry/exit fees in the one-trade risk budget for both arms.
            per_contract = round((plan["width"] - plan["credit"]) * 10_000) + 4 * LEG_FEE
            qty = min(plan["qty"], int(capital * OPT_MAX_LOSS_PCT / 100) // max(1, per_contract),
                      short["bs"], long["as"])
            if qty < 1:
                plan = {"ok": False, "note": "insufficient size or fee-inclusive risk budget"}
            else:
                plan = dict(plan, qty=qty, short_at=short["at"], long_at=long["at"])
        result.append({"underlying": item["underlying"], "iv_rv": item["iv_rv"], "plan": plan})
    return result, rank_scan(result)


def apply(con, slot, now, inputs):
    day = now.date()
    result = {"gaps": dict(inputs.get("errors", {})), "arms": {}, "ranking": None}
    entry = slot == "10:30"
    items = []
    panel = inputs.get("panel")
    entry_ready = entry and panel and not result["gaps"].get("entry")
    if entry_ready and panel["^VIX"][0] <= VIX_MAX:
        items, missing = candidates(panel, inputs["chains"], now)
        result["gaps"].update(missing)
        entry_ready = not missing
    vix = panel["^VIX"][0] if panel else None
    if entry_ready:
        plans, ranked = ranked_plans(items, day, SEED)
        result["ranking"] = {"capital_cents": SEED, "vix": vix,
                             "eligible": [c["underlying"] for c in ranked] if vix <= VIX_MAX else [],
                             "candidates": [{"symbol": c["underlying"], "iv_rv": c["iv_rv"],
                                             "spread_ok": c["plan"]["ok"], "reason": c["plan"].get("note")}
                                            for c in plans]}
    for account in con.execute("SELECT * FROM arms ORDER BY name").fetchall():
        arm, cash = account["name"], account["cash"]
        pos = json.loads(account["position"]) if account["position"] else None
        events = []
        mark = None
        if pos:
            raw = inputs.get("quotes", {})
            qs = [quote_row(code, raw.get(code, {}), now) for code in (pos["short_sym"], pos["long_sym"])]
            if date.fromisoformat(pos["expiry"]) < day:
                result["gaps"][arm] = "expired position requires settlement review"
            elif not all(qs):
                result["gaps"][arm] = "missing current exit quote"
            else:
                short, long = qs
                debit = close_debit(short, long)
                qty = pos["qty"]
                mark = round(debit * 10_000) * qty
                decision = exit_decision(pos, debit, day, pos["stop_breach"])
                if pos["opened"] != str(day):
                    pos["stop_breach"] = stop_breached(pos, debit)
                if decision["action"] == "close":
                    if min(short["as"], long["bs"]) < qty:
                        result["gaps"][arm] = "exit quote size below position size"
                    else:
                        px = tp_limit(pos) if decision["reason"].startswith("止盈") else debit
                        gross = round((pos["credit"] - px) * 10_000) * qty
                        cash -= round(px * 10_000) * qty + 2 * LEG_FEE * qty
                        events.append({"kind": "close", "underlying": pos["underlying"], "qty": qty,
                                       "debit": px, "reason": decision["reason"], "gross_cents": gross,
                                       "net_cents": gross - 4 * LEG_FEE * qty,
                                       "quotes_at": [short["at"], long["at"]]})
                        pos, mark = None, None
        if entry and pos is None:
            if not entry_ready:
                events.append({"kind": "entry_data_gap"})
            elif vix > VIX_MAX:
                events.append({"kind": "cash", "reason": "VIX gate"})
            else:
                pool = items if arm == "scan" else [c for c in items if c["underlying"] == "TLT"]
                _, ranked = ranked_plans(pool, day, cash)
                if not ranked:
                    events.append({"kind": "cash", "reason": "no qualifying spread"})
                else:
                    c = ranked[0]
                    p = c["plan"]
                    pos = {k: p[k] for k in ("qty", "credit", "short_sym", "long_sym", "width")}
                    pos.update(underlying=c["underlying"], expiry=str(p["expiry"]), opened=str(day),
                               stop_breach=False)
                    qty = p["qty"]
                    cash += round(p["credit"] * 10_000) * qty - 2 * LEG_FEE * qty
                    rows = {r["symbol"]: r for item in pool if item["underlying"] == c["underlying"]
                            for r in item["rows"]}
                    mark = round(close_debit(rows[p["short_sym"]], rows[p["long_sym"]]) * 10_000) * qty
                    events.append({"kind": "open", **pos, "iv_rv": c["iv_rv"],
                                   "quotes_at": [p["short_at"], p["long_at"]]})
        con.execute("UPDATE arms SET cash=?, position=? WHERE name=?",
                    (cash, json.dumps(pos) if pos else None, arm))
        nav = cash if not pos else (cash - mark if mark is not None else None)
        result["arms"][arm] = {"cash_cents": cash, "nav_cents": nav, "position": pos, "events": events}
    return result


def summary(con, as_of=None):
    records = list(con.execute("SELECT day,slot,observed,payload FROM observations WHERE day<=? ORDER BY day,slot",
                               (str(as_of or date.max),)))
    leaders, exclusive, contributions = Counter(), Counter(), {a: {} for a in ARMS}
    eligible_days = empty = gap_days = 0
    last = session_entry = None
    report_day = str(as_of) if as_of else (records[-1]["day"] if records else None)
    session_events = []
    report_slots, gap_slots = [], {}
    for rec in records:
        r = json.loads(rec["payload"])
        if rec["day"] == report_day:
            report_slots.append(rec["slot"])
            if r.get("gaps"):
                gap_slots[rec["slot"]] = r["gaps"]
        if r.get("closed_session"):
            continue
        if rec["slot"] == "10:30":
            if rec["day"] == report_day:
                session_entry = {"at": rec["observed"], "ranking": r["ranking"], "gaps": r["gaps"]}
            if r["ranking"] is None:
                gap_days += 1
            else:
                pool = r["ranking"]["eligible"]
                if pool:
                    eligible_days += 1
                    leaders[pool[0]] += 1
                    if len(pool) == 1:
                        exclusive[pool[0]] += 1
                else:
                    empty += 1
        for arm, data in r["arms"].items():
            for e in data["events"]:
                if rec["day"] == report_day:
                    session_events.append({"arm": arm, "slot": rec["slot"], **e})
                if e["kind"] in ("open", "close"):
                    c = contributions[arm].setdefault(e["underlying"], {"opens": 0, "closes": 0, "net_cents": 0})
                    if e["kind"] == "open":
                        c["opens"] += 1
                    else:
                        c["closes"] += 1
                        c["net_cents"] += e["net_cents"]
        last = {"day": rec["day"], "slot": rec["slot"], "observed": rec["observed"], **r}
    nav_delta = None
    if last and last["day"] == report_day:
        navs = [last["arms"][a]["nav_cents"] for a in ARMS]
        if None not in navs:
            nav_delta = navs[0] - navs[1]
    return {"rule": RULE, "start": con.execute("SELECT start FROM config").fetchone()[0],
            "initial_cents_per_arm": SEED, "fee_cents_per_leg_contract_side": LEG_FEE,
            "eligible_days": eligible_days, "empty_days": empty, "entry_gap_days": gap_days,
            "first_by_symbol": dict(leaders), "only_by_symbol": dict(exclusive),
            "performance_by_symbol": contributions, "report_day": report_day, "session_entry": session_entry,
            "report_slots": report_slots, "gap_slots": gap_slots, "session_events": session_events,
            "scan_minus_tlt_nav_cents": nav_delta, "last": last}
