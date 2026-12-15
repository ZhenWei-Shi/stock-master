"""Prospective performance split, including transition cohorts and missing dates."""
from datetime import date
from statistics import mean
import math

from ..factor_lab.h4_validation import evaluate_h4
from ..kline_rules import RULE_HASH, sha256
from ..kline_market import expected_dates
from .inputs import read
from .market import CUTOVER, parse_stamp


def period(start, end):
    if start > end:
        raise ValueError("inverted observation interval")
    if start > CUTOVER:
        return "after"
    return "transition" if end > CUTOVER else "before"


def official(root, day):
    path = root / "ledger/signals" / (str(day) + ".json")
    signal = read(path)
    folder = root / "market" / str(day)
    meta = read(folder / "provenance.json")
    if (signal["date"] != str(day) or meta["as_of_session"] != str(day)
            or parse_stamp(signal["frozen_at_utc"]).date() != day
            or signal["rules_sha256"] != RULE_HASH
            or signal["panel_sha256"] != meta["panel_sha256"]
            or sha256(folder / "panel.csv") != signal["panel_sha256"]):
        raise ValueError("unverified signal: " + str(day))
    parent = set(signal["groups"]["eligible"])
    if len(parent) != len(signal["groups"]["eligible"]) or not parent <= set(meta["equities"]):
        raise ValueError("unverified eligible universe")
    for k in "ABC":
        group = signal["groups"][k]
        if not set(group) <= parent or len(group) != len(set(group)):
            raise ValueError("invalid nested groups")
        parent = set(group)
    return signal


def kline(root, as_of):
    first = date(2026, 11, 30)
    dates = sorted({d for year in range(first.year, as_of.year + 1)
                    for d in expected_dates(min(date(year, 12, 31), as_of))[1] if first <= d <= as_of})
    result = {"missing": [], "as_of": str(as_of)}
    for group in ("before", "after", "transition"):
        result[group] = {k: dict(days=0, picks=0, no_signal=0, unresolved=0, net=[], excess=[]) for k in "ABC"}
    for i, day in enumerate(dates):
        path = root / "ledger/signals" / (str(day) + ".json")
        if not path.exists():
            result["missing"].append(str(day))
            continue
        signal = official(root, day)
        matured = i + 6 < len(dates)
        end = dates[i+6] if matured else as_of
        label = period(day, end)
        outcome = root / "ledger/outcomes" / path.name
        record = None
        if outcome.exists():
            record = read(outcome)
            if (not matured or record["date"] != str(day) or record["signal_sha256"] != sha256(path)
                    or record["entry"] != str(dates[i+1]) or record["exit"] != str(end)
                    or not str(end) <= record["outcome_market_as_of"] <= str(as_of)
                    or record["outcome_market_sha256"] != sha256(
                        root / "market" / record["outcome_market_as_of"] / "panel.csv")):
                raise ValueError("unverified outcome: " + str(day))
        for k, row in result[label].items():
            count = len(signal["groups"][k])
            row["days"] += 1
            row["picks"] += count
            if not count:
                row["no_signal"] += 1
                continue
            comp = record["comparisons"][k] if record else None
            if not comp or comp["status"] != "evaluated":
                row["unresolved"] += 1
                continue
            if comp["n"] != count or not all(math.isfinite(comp[key]) for key in ("net", "excess_draw")):
                raise ValueError("invalid outcome values")
            row["net"].append(comp["net"])
            row["excess"].append(comp["excess_draw"])
    for key in ("before", "after", "transition"):
        for row in result[key].values():
            row["evaluated_days"] = len(row["net"])
            for field in ("net", "excess"):
                row[field] = mean(row[field]) if row[field] else None
    return result


def h4(trades):
    cohorts = {k: [] for k in ("before", "after", "transition")}
    for trade in trades:
        if trade.get("pool") != "v2":
            continue
        entry = date.fromisoformat(trade["date"])
        exit_day = date.fromisoformat(trade["exit_date"]) if trade.get("exit_date") else entry
        cohorts[period(entry, exit_day)].append(trade)
    fields = ("evaluated_signal", "evaluated_dates", "pending_signal", "mean_net_signal",
              "mean_net_control", "mean_excess_control", "mean_net_signal_after_stress", "hac")
    results = {}
    for key, records in cohorts.items():
        stats = evaluate_h4(records)
        results[key] = {field: stats[field] for field in fields}
    return results
