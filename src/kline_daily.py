"""Collect or reuse today's public bars, then freeze and mature research cohorts."""
import argparse
from datetime import date, datetime, time, timedelta
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from .fetcher import NYSEHolidayCalendar


NY = ZoneInfo("America/New_York")
REPO = Path(__file__).resolve().parents[1]


def check_session(as_of, now):
    if now.utcoffset() is None:
        raise ValueError("timezone_required")
    local = now.astimezone(NY)
    if local.date() != as_of:
        raise ValueError("requires_current_new_york_date")
    if local.time() < time(16):
        raise ValueError("before_16_et")
    if as_of.weekday() >= 5:
        raise ValueError("not_a_trading_session")
    # The shared calendar observes Saturday New Year's on Friday; NYSE
    # specifically remains open that Friday (e.g. 2027-12-31).
    next_day = as_of + timedelta(days=1)
    open_new_years_eve = (next_day.month, next_day.day, next_day.weekday()) == (1, 1, 5)
    if not open_new_years_eve and len(NYSEHolidayCalendar().holidays(as_of, as_of)):
        raise ValueError("not_a_trading_session")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, type=date.fromisoformat)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    day = args.as_of.isoformat()
    root = args.root.resolve()
    market = root/"market"/day
    ledger = root/"ledger"
    stage = "session"
    try:
        check_session(args.as_of, datetime.now(NY))
        stage = "market"
        # The collector validates completed archives offline and locks new
        # acquisitions. Re-enter it even when a panel or directory exists.
        subprocess.run([sys.executable, "-m", "src.kline_market", "--as-of", day,
                        "--output-dir", str(market)], cwd=REPO, timeout=300, check=True)
        stage = "session"
        check_session(args.as_of, datetime.now(NY))
        stage = "screen"
        # Existing signals still need label maturity; leave result idempotency
        # and the SPY session sequence to the ledger owner.
        screen = subprocess.run([sys.executable, "-m", "src.kline_screen", "daily", "--as-of", day,
                                 "--panel", str(market/"panel.csv"), "--ledger", str(ledger)],
                                cwd=REPO, timeout=90, check=True, stdout=subprocess.PIPE,
                                text=True, encoding="utf-8")
        report = json.loads(screen.stdout)
        if (not isinstance(report, dict) or report.get("date") != day
                or not isinstance(report.get("groups"), dict) or not isinstance(report.get("signal"), str)
                or not all(isinstance(report.get(k), list) for k in ("settled_now", "pending", "unresolved"))):
            raise ValueError("invalid_screen_receipt")
    except ValueError as exc:
        reason = str(exc)
    except subprocess.CalledProcessError as exc:
        reason = f"child_exit_{exc.returncode}"
    except subprocess.TimeoutExpired:
        reason = "child_timeout"
    except OSError as exc:
        reason = type(exc).__name__
    else:
        print(json.dumps(dict(status="completed", as_of=day, market=str(market), ledger=str(ledger),
                              research=report)))
        return 0
    print(json.dumps(dict(status="incomplete", as_of=day, stage=stage, reason=reason)))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
