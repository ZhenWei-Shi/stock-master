"""Research-only CLI for historical comparisons and immutable prospective cohorts."""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .factor_lab.cache import read_cache
from .factor_lab.metrics import hac_mean, holm_adjust
from .factor_lab.publication import publish_json
from .kline_rules import PARENTS, RULE_HASH, RULES, ScreenPanel, compare, sha256

ET = ZoneInfo("America/New_York")


def period_result(panel, start, end):
    indices = np.flatnonzero((panel.dates >= start) & (panel.dates <= end))
    if len(indices) < 7:
        raise ValueError("Incomplete study period")
    daily = {}
    for i in indices[:-6]:
        day = panel.dates[i]
        members = panel.members(i)
        draws = panel.draws(day, members)
        daily[day.date().isoformat()] = compare(panel.forward_returns(i), members, draws)
    summary = {}
    for key in PARENTS:
        rows = [values[key] for values in daily.values()]
        usable = [r for r in rows if r["status"] == "evaluated"]
        metrics = ("gross", "net", "net_stress", "control_net", "excess_draw", "excess_expected")
        summary[key] = {
            "signal_days": sum(r["n"] > 0 for r in rows), "zero_days": sum(r["n"] == 0 for r in rows),
            "empty_after_filter_days": sum(r["n"] == 0 and r["parent_n"] > 0 for r in rows),
            "incomplete_days": sum(r["status"] == "incomplete_outcomes" for r in rows),
            "evaluated_days": len(usable), "distinct_subset_days": sum(r["n"] < r["parent_n"] for r in usable),
            "stock_signals": sum(r["n"] for r in rows),
            "means": {k: float(np.mean([r[k] for r in usable])) if usable else None for k in metrics},
            "hac_draw_active_dates": hac_mean([r["excess_draw"] for r in usable], max_lag=5)}
    adjusted = holm_adjust({k: row["hac_draw_active_dates"]["p"] for k, row in summary.items()})
    for key in summary:
        summary[key]["holm_p"] = adjusted[key]
    return {"start": start, "end": end, "sessions": len(indices), "label_eligible_sessions": len(daily),
            "end_boundary_sessions_omitted": 6, "layers": summary, "by_signal_date": daily}


def historical(cache, symbols):
    frame, manifest = read_cache(cache)
    # Sealed sessions may be present on disk. Drop them before computing any study matrix.
    frame = frame.loc[frame.date <= RULES["history"][-1][1]]
    panel = ScreenPanel(frame, symbols)
    return {"rule": RULES["id"], "rules_sha256": RULE_HASH,
            "manifest_sha256": sha256(cache / "manifest.json"), "source_rows": manifest["row_count"],
            "reserved_evaluated": False, "units": "decimal return per five-session cohort",
            "periods": [period_result(panel, start, end) for start, end in RULES["history"]]}


def read_json(path):
    return json.loads(path.read_bytes())


def record_once(path, record):
    try:
        publish_json(path, record)
    except FileExistsError:
        stored = read_json(path)
        # Local collection timestamps can vary if concurrent workers produce the same observations.
        if {k: v for k, v in stored.items() if k != "frozen_at_utc"} != {
            k: v for k, v in record.items() if k != "frozen_at_utc"
        }:
            raise ValueError(f"Conflicting immutable research record: {path}")


def daily(market_path, ledger, as_of, symbols, now=None):
    now = now or datetime.now(timezone.utc)
    local = now.astimezone(ET)
    if as_of.isoformat() < RULES["forward_start"] or as_of != local.date() or local.time() < time(16):
        raise ValueError("Forward freeze requires today's date after 16:00 New York")
    frame = pd.read_csv(market_path, parse_dates=["date"])
    panel = ScreenPanel(frame, symbols)
    if panel.dates[-1].date() != as_of:
        raise ValueError("Latest SPY session must match the requested completed close")
    on_day = frame.loc[frame.date == pd.Timestamp(as_of)]
    if set(on_day.symbol) != set(symbols) | {"SPY"}:
        raise ValueError("Missing symbol on requested day")
    last = len(panel.dates) - 1
    snapshot = panel.freeze(last)
    if not snapshot["groups"]["eligible"]:
        raise ValueError("No eligible stocks; insufficient warmup or data coverage")
    signals = ledger / "signals"
    outcomes = ledger / "outcomes"
    path = signals / f"{as_of.isoformat()}.json"
    snapshot.update(frozen_at_utc=now.isoformat(), panel_sha256=sha256(market_path),
                    rules_sha256=RULE_HASH)
    record_once(path, snapshot)
    symbol_index = {symbol: i for i, symbol in enumerate(panel.symbols)}
    pending, settled, unresolved = [], [], []
    for signal in sorted(signals.glob("????-??-??.json")):
        outcome = outcomes / signal.name
        if outcome.exists():
            saved = read_json(outcome)
            if saved["signal_sha256"] != sha256(signal):
                raise ValueError(f"Outcome does not match its frozen signal: {signal}")
            if any(r["status"] == "incomplete_outcomes" for r in saved["comparisons"].values()):
                unresolved.append(signal.stem)
            continue
        frozen = read_json(signal)
        if (frozen["rule"] != RULES["id"] or frozen["rules_sha256"] != snapshot["rules_sha256"]
                or frozen["date"] != signal.stem or signal.stem < RULES["forward_start"]
                or signal.stem > as_of.isoformat()):
            raise ValueError(f"Unknown or mismatched prospective signal: {signal}")
        i = panel.dates.get_indexer([pd.Timestamp(frozen["date"])])[0]
        if i < 0:
            unresolved.append(signal.stem)
            continue
        if i + 6 > last:
            pending.append(signal.stem)
            continue
        members = {k: np.array([symbol_index[s] for s in group], dtype=int)
                   for k, group in frozen["groups"].items()}
        controls = {k: np.array([symbol_index[s] for s in group], dtype=int)
                    for k, group in frozen["controls"].items()}
        results = compare(panel.forward_returns(i), members, controls)
        if any(r["status"] == "incomplete_outcomes" for r in results.values()):
            unresolved.append(signal.stem)
        # Preserve each comparison's first observed label, including missing outcomes.
        # A missing price in A's wider control pool must not erase a complete B or C.
        record_once(outcome, {"rule": RULES["id"], "signal_sha256": sha256(signal),
                              "outcome_market_sha256": snapshot["panel_sha256"],
                              "outcome_market_as_of": as_of.isoformat(),
                              "date": signal.stem, "entry": str(panel.dates[i + 1].date()),
                              "exit": str(panel.dates[i + 6].date()), "comparisons": results})
        settled.append(signal.stem)
    return {"date": as_of.isoformat(), "signal": str(path), "groups": snapshot["groups"],
            "settled_now": settled, "pending": pending, "unresolved": unresolved}


def main():
    from .kline_market import load_symbols

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    hist = sub.add_parser("history")
    hist.add_argument("--cache", type=Path, required=True)
    hist.add_argument("--output", type=Path, required=True)
    live = sub.add_parser("daily")
    live.add_argument("--as-of", type=date.fromisoformat, required=True)
    live.add_argument("--panel", type=Path, required=True)
    live.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()
    stocks = sorted(set(load_symbols()) - {"SPY"})
    if args.mode == "history":
        payload = historical(args.cache, stocks)
        record_once(args.output, payload)
        print(json.dumps([p["layers"] for p in payload["periods"]], indent=2))
    else:
        print(json.dumps(daily(args.panel, args.ledger, args.as_of, stocks)))


if __name__ == "__main__":
    main()
