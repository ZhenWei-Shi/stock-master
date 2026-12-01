"""Closed-bar research signals, matched cohorts and five-session outcomes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .factor_lab.cache import validate_panel
from .factor_lab.evaluation import _random_members

REGISTER = Path(__file__).resolve().parents[1] / "research" / "kline_v1.json"
RULES = json.loads(REGISTER.read_bytes())
RULE_HASH = hashlib.sha256(json.dumps(RULES, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
PARENTS = {"A": "eligible", "B": "A", "C": "B"}
SEED = 20261130
ROUNDTRIP, STRESS = (bp / 10_000 for bp in RULES["cost_bps"])


class ScreenPanel:
    """Matrices on SPY's observed sessions, without forward filling or calendar-day shifts."""

    def __init__(self, frame, symbols):
        frame = validate_panel(frame)
        self.symbols = sorted(symbols)
        if set(frame.symbol) != set(self.symbols) | {"SPY"} or "SPY" in self.symbols:
            raise ValueError("Unexpected research universe or missing SPY")
        self.dates = pd.DatetimeIndex(frame.loc[frame.symbol == "SPY", "date"])
        if not frame.date.isin(self.dates).all():
            raise ValueError("Stock date outside the SPY calendar")
        pivot = frame.pivot(index="date", columns="symbol")
        close = pivot["close"][self.symbols]
        volume = pivot["volume"][self.symbols]
        valid = volume.gt(0)
        prior_high = pivot["high"][self.symbols].where(valid).shift(1).rolling(20).max()
        mean_volume = volume.where(valid).shift(1).rolling(20).mean()
        relative_volume = volume / mean_volume
        hist = pd.DataFrame(index=close.index, columns=self.symbols, dtype=float)
        for symbol in self.symbols:
            good = valid[symbol]
            # Restart the EMA after missing or zero-volume sessions, including any halt.
            for _, series in close.loc[good, symbol].groupby((~good).cumsum()[good]):
                fast = series.ewm(span=12, adjust=False).mean()
                slow = series.ewm(span=26, adjust=False).mean()
                macd = fast - slow
                hist.loc[series.index, symbol] = macd - macd.ewm(span=9, adjust=False).mean()
        eligible = valid.rolling(120, min_periods=120).sum().eq(120)
        a = eligible & close.gt(prior_high)
        b = a & relative_volume.ge(1.5)
        c = b & hist.gt(0)
        self.groups = {key: value.to_numpy() for key, value in
                       (("eligible", eligible), ("A", a), ("B", b), ("C", c))}
        self.details = {"close": close, "prior_high": prior_high, "relative_volume": relative_volume,
                        "macd_hist": hist.where(eligible)}
        self.adjusted_open = (pivot["open"][self.symbols] * pivot["adj_close"][self.symbols]
                              / close).where(valid).to_numpy()

    def members(self, row):
        return {name: np.flatnonzero(mask[row]) for name, mask in self.groups.items()}

    def draws(self, date, members):
        controls = {}
        for layer, parent in PARENTS.items():
            pool = members[parent]
            sample = _random_members(SEED, date, [self.symbols[j] for j in pool], len(members[layer]))
            controls[layer] = pool[sample]
        return controls

    def forward_returns(self, row):
        return self.adjusted_open[row + 6] / self.adjusted_open[row + 1] - 1

    def freeze(self, row):
        date = self.dates[row]
        members = self.members(row)
        draws = self.draws(date, members)
        details = {}
        for j, symbol in enumerate(self.symbols):
            d = {k: float(df.iat[row, j]) if pd.notna(df.iat[row, j]) else None
                 for k, df in self.details.items()}
            passed = [k for k in PARENTS if self.groups[k][row, j]]
            d["through"] = passed[-1] if passed else None
            if not self.groups["eligible"][row, j]:
                d["reason"] = "insufficient_contiguous_history_or_invalid_volume"
            else:
                d["reason"] = {None: "close_not_above_prior_high", "A": "relative_volume_below_1.5",
                               "B": "macd_hist_not_positive", "C": "all_pass"}[d["through"]]
            details[symbol] = d
        return {"rule": RULES["id"], "date": date.date().isoformat(), "seed": SEED, "stocks": details,
                "groups": {k: [self.symbols[j] for j in indices] for k, indices in members.items()},
                "controls": {k: [self.symbols[j] for j in indices] for k, indices in draws.items()}}


def compare(returns, members, controls):
    comparisons = {}
    for layer, parent in PARENTS.items():
        selected, pool = members[layer], members[parent]
        row = {"n": len(selected), "parent_n": len(pool)}
        if not len(selected):
            row["status"] = "no_signal"
        elif not np.isfinite(returns[pool]).all():
            row["status"] = "incomplete_outcomes"
        else:
            gross = float(returns[selected].mean())
            control = float(returns[controls[layer]].mean())
            parent_mean = float(returns[pool].mean())
            row.update(status="evaluated", gross=gross, net=gross - ROUNDTRIP,
                       net_stress=gross - STRESS, control_net=control - ROUNDTRIP,
                       excess_draw=gross - control, excess_expected=gross - parent_mean)
        comparisons[layer] = row
    return comparisons


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
