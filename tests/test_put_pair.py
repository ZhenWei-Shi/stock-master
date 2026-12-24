from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

import pytest

from src import put_pair as pair, put_pair_run as run
from src.options_auto import SCAN_UNIVERSE


class Feed:
    def __init__(self):
        self.now = datetime(2026, 12, 2, 10, 30, tzinfo=run.ET)
        self.ratios = {s: .8 for s in SCAN_UNIVERSE}
        self.ratios["TLT"] = 1.4
        self.debit = .08
        self.missing = self.stale = False
        self.is_open = True

    def clock(self):
        return {"is_open": self.is_open, "timestamp": self.now.isoformat(),
                "next_close": self.now.replace(hour=16, minute=0).isoformat()}

    def calendar(self, day):
        return [{"date": str(day), "close": "13:00"}]

    def snap(self, bid, ask, delta, iv):
        ts = self.now - timedelta(seconds=100 if self.stale else 4)
        return {"latestQuote": {"bp": bid, "ap": ask, "bs": 1, "as": 1, "t": ts.isoformat()},
                "greeks": {"delta": delta}, "impliedVolatility": iv}

    def chain(self, symbol, spot, day):
        if self.missing and symbol == "QQQ":
            return {}
        root = symbol + (day + timedelta(days=35)).strftime("%y%m%d") + "P"
        iv = self.ratios[symbol] * .1
        return {root + "00100000": self.snap(.50, .55, -.20, iv),
                root + "00099000": self.snap(.30, .34, -.15, iv)}

    def quotes(self, symbols):
        return {s: self.snap(.30, .30 + self.debit, -.20, .2) for s in symbols}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    db = tmp_path / "forward.sqlite"
    feed = Feed()
    pair.initialize(db, feed.now.date())
    monkeypatch.setattr(run, "underlying_panel",
                        lambda day: {**{s: (100, .1) for s in SCAN_UNIVERSE}, "^VIX": (20, .1)})
    return db, feed


def tick(db, feed):
    return run.observe(db, feed, lambda: feed.now)


def test_same_tlt_same_pnl_and_no_duplicate(setup):
    db, f = setup
    opened = tick(db, f)["result"]
    assert opened["ranking"]["eligible"] == ["TLT"]
    assert opened["arms"]["fixed_tlt"] == opened["arms"]["scan"]
    assert opened["arms"]["scan"]["cash_cents"] == 201586
    assert tick(db, f)["status"] == "already_recorded"
    f.now += timedelta(days=1)
    f.now = f.now.replace(hour=9, minute=45)
    done = tick(db, f)["result"]["arms"]
    assert done["scan"] == done["fixed_tlt"]
    assert done["scan"]["events"][0]["net_cents"] == 772
    assert done["scan"]["cash_cents"] == 200772
    with pair.connect(db, True) as con:
        r = pair.summary(con)
        assert r["scan_minus_tlt_nav_cents"] == 0
        assert r["only_by_symbol"] == {"TLT": 1}
        assert r["performance_by_symbol"]["scan"]["TLT"]["net_cents"] == 772
        assert con.execute("SELECT count(*) FROM inputs").fetchone()[0] == 2
    with pytest.raises(FileExistsError):
        pair.initialize(db, f.now.date())


def test_other_symbol_can_win_or_tlt_stay_in_cash(setup):
    db, f = setup
    f.ratios.update(IWM=1.5, TLT=.9)
    r = tick(db, f)["result"]
    assert r["arms"]["scan"]["position"]["underlying"] == "IWM"
    assert r["arms"]["fixed_tlt"]["position"] is None
    assert r["arms"]["fixed_tlt"]["events"] == [{"kind": "cash", "reason": "no qualifying spread"}]


@pytest.mark.parametrize("scenario", ["thin", "stale", "no_signal", "closed"])
def test_empty_observations(setup, scenario):
    db, f = setup
    f.missing = scenario == "thin"
    f.stale = scenario == "stale"
    f.is_open = scenario != "closed"
    if scenario == "no_signal":
        f.ratios["TLT"] = .9
    r = tick(db, f)
    if scenario == "closed":
        assert r["result"] == {"closed_session": True}
    else:
        gap = scenario != "no_signal"
        assert (r["status"] == "partial") == gap
        assert (r["result"]["ranking"] is None) == gap
        assert all(a["cash_cents"] == 200000 and a["position"] is None for a in r["result"]["arms"].values())


def test_missing_and_repeat_do_not_add_stop_breach(setup):
    db, f = setup
    tick(db, f)
    f.now = (f.now + timedelta(days=1)).replace(hour=9, minute=45)
    f.debit = .51
    first = tick(db, f)["result"]["arms"]["scan"]
    assert first["position"]["stop_breach"]
    assert tick(db, f)["status"] == "already_recorded"
    f.now = f.now.replace(hour=10, minute=30)
    f.stale = True
    gap = tick(db, f)["result"]["arms"]["scan"]
    assert gap["nav_cents"] is None and gap["position"]["stop_breach"]
    f.stale = False
    f.now = f.now.replace(hour=11, minute=5)
    last = tick(db, f)["result"]["arms"]["scan"]
    assert last["position"] is None and last["events"][0]["net_cents"] == -3528


def test_runtime_gates(setup):
    db, f = setup
    f.now = f.now.replace(hour=22)
    assert tick(db, f)["status"] == "outside_window"
    f.now = f.now.replace(hour=10, minute=30)
    times = iter((f.now, f.now + timedelta(minutes=6)))
    assert run.observe(db, f, lambda: next(times))["status"] == "partial"
    with pair.connect(db, True) as con:
        assert all(row["position"] is None for row in con.execute("SELECT position FROM arms"))


def test_parallel_wakes_record_one_pair(setup):
    db, f = setup
    with ThreadPoolExecutor(2) as pool:
        statuses = list(pool.map(lambda _: tick(db, f)["status"], range(2)))
    assert sorted(statuses) == ["already_recorded", "recorded"]
    with pair.connect(db, True) as con:
        assert con.execute("SELECT count(*) FROM observations").fetchone()[0] == 1
        assert [a["cash"] for a in con.execute("SELECT cash FROM arms")] == [201586, 201586]


def test_distinct_winners_and_shared_tie_order(setup):
    db, f = setup
    f.ratios["IWM"] = f.ratios["TLT"]
    r = tick(db, f)["result"]
    assert r["ranking"]["eligible"] == ["IWM", "TLT"]
    assert r["arms"]["scan"]["position"]["underlying"] == "IWM"
    assert r["arms"]["fixed_tlt"]["position"]["underlying"] == "TLT"


def test_high_vix_cash_even_without_chains(setup, monkeypatch):
    db, f = setup
    monkeypatch.setattr(run, "underlying_panel", lambda day: {"^VIX": (36, .1)})
    r = tick(db, f)
    assert r["status"] == "recorded" and r["result"]["ranking"]["eligible"] == []
    assert all(a["events"] == [{"kind": "cash", "reason": "VIX gate"}] for a in r["result"]["arms"].values())
