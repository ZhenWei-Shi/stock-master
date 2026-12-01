from datetime import date, datetime, timezone
import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from src import kline_daily as daily


@pytest.mark.parametrize(("day", "stamp", "error"), [
    ("2026-11-30", "2026-11-30T20:59:59+00:00", "before_16_et"),
    ("2026-11-30", "2026-12-01T05:00:00+00:00", "requires_current_new_york_date"),
    ("2026-11-26", "2026-11-26T22:15:00+00:00", "not_a_trading_session"),
    ("2026-11-28", "2026-11-28T22:15:00+00:00", "not_a_trading_session"),
    ("2026-07-03", "2026-07-03T22:15:00+00:00", "not_a_trading_session"),
])
def test_rejects_early_holiday_weekend_and_other_dates(day, stamp, error):
    with pytest.raises(ValueError, match=error):
        daily.check_session(date.fromisoformat(day), datetime.fromisoformat(stamp))


@pytest.mark.parametrize("day", ["2026-11-27", "2026-11-30", "2027-12-31"])
def test_after_close_sessions(day):
    daily.check_session(date.fromisoformat(day), datetime.fromisoformat(day+"T17:15:00-05:00"))


def test_repeat_runs_market_validator_and_maturity_even_with_existing_panel(tmp_path, capsys):
    day = "2026-11-30"
    market = tmp_path/"market"/day
    market.mkdir(parents=True)
    (market/"panel.csv").touch()
    with patch.object(daily, "datetime") as clock, patch.object(daily.subprocess, "run") as run:
        clock.now.return_value = datetime(2026, 11, 30, 22, 15, tzinfo=timezone.utc)
        run.return_value.stdout = json.dumps(dict(date=day, signal="signals/today.json", groups={},
                                                  settled_now=["2026-11-19"], pending=[day], unresolved=[]))
        for _ in range(2):
            assert daily.main(["--as-of", day, "--root", str(tmp_path)]) == 0
            result = json.loads(capsys.readouterr().out)
            assert result["status"] == "completed"
            assert result["research"]["settled_now"] == ["2026-11-19"]
    args = [c.args[0] for c in run.call_args_list]
    assert args[:2] == args[2:]
    assert args[0] == [sys.executable, "-m", "src.kline_market", "--as-of", day, "--output-dir", str(market)]
    assert args[1] == [sys.executable, "-m", "src.kline_screen", "daily", "--as-of", day,
                       "--panel", str(market/"panel.csv"), "--ledger", str(tmp_path/"ledger")]
    assert all(call.kwargs["cwd"] == daily.REPO and call.kwargs["check"] for call in run.call_args_list)


def test_collector_failure_keeps_ledger_untouched(tmp_path, capsys):
    with patch.object(daily, "datetime") as clock, patch.object(daily.subprocess, "run") as run:
        clock.now.return_value = datetime(2026, 11, 30, 22, 15, tzinfo=timezone.utc)
        run.side_effect = subprocess.CalledProcessError(3, "collector")
        assert daily.main(["--as-of", "2026-11-30", "--root", str(tmp_path)]) == 2
    assert run.call_count == 1
    assert not (tmp_path/"ledger").exists()
    assert json.loads(capsys.readouterr().out)["stage"] == "market"


def test_midnight_after_collection_prevents_previous_date_freeze(tmp_path, capsys):
    with patch.object(daily, "datetime") as clock, patch.object(daily.subprocess, "run") as run:
        clock.now.side_effect = [datetime(2026, 12, 1, 4, 59, tzinfo=timezone.utc),
                                 datetime(2026, 12, 1, 5, 0, tzinfo=timezone.utc)]
        assert daily.main(["--as-of", "2026-11-30", "--root", str(tmp_path)]) == 2
    assert run.call_count == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "requires_current_new_york_date"
