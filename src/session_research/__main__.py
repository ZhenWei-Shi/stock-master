"""Scheduled, independent research companion for the stock-window archives."""
import argparse
from datetime import datetime, time
import json
from pathlib import Path
import sys

from ..factor_lab.publication import publish_json, replace_json
from ..kline_market import _archive_lock
from .alert_history import STAMP
from .night_slot import once, window
from .auction import closing_check
from .inputs import account, receipt, schedule
from .market import ET, Market, session
from .recovery import reconstruct
from .risk import observe
from .segments import segment_report
from .study import h4, kline, official


def compare_periods(local, day, output):
    root = local / "kline-v1/forward"
    snapshot = account(local, receipt(local, day))
    result = {"through": str(day), "kline": kline(root, day),
              "overnight_factor": h4(snapshot["files"]["overnight_lab.json"]["data"]["trades"]),
              "basis": "Date-weighted. Entry windows spanning Dec 6 separate. Excludes supplements."}
    replace_json(output / "comparison" / (str(day) + ".json"), result)
    return result


def close(local, day, calendar, market, output):
    record = reconstruct(local, day, calendar, market, output)
    if record["status"] == "official_available":
        record["groups"] = official(local / "kline-v1/forward", day)["groups"]
    return {"date": str(day), "source": record["status"], "groups": {k: record["groups"][k] for k in "ABC"}}


def run(mode, local, now, *, clock=None):
    output = local / "extended-session-watch"
    output.mkdir(parents=True, exist_ok=True)
    calendar = schedule(local, now)
    day = now.date()
    with _archive_lock(output / ".research.lock"):
        if mode == "night":
            if clock is not None:
                locked = clock()
                if locked < now or window(locked) != window(now):
                    return {"status": "outside_window"}
                now = locked
            target, segment = session(now, calendar)
            if segment not in ("overnight", "pre"):
                return {"status": "outside_session", "date": str(target)}
            return once(output, now, lambda: observe(local, now, calendar, Market()))
        if day not in calendar:
            return {"status": "holiday"}
        if now.time() < time(17, 30):
            raise ValueError("closing window not due")
        market = Market() if mode == "close" else None
        result = {"date": str(day), "errors": {}}
        if mode == "close":
            try:
                result["review"] = close(local, day, calendar, market, output)
            except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
                result["errors"]["review"] = str(exc)[:220]
            try:
                segments = segment_report(day, calendar, market, output)
                rows = segments["stocks"]
                result["regular_ratios"] = sum(item["relative_regular"] is not None for item in rows.values())
                result["night_rows"] = sum(item["overnight"] is not None for item in rows.values())
                if "review" in result:
                    names = result["review"]["groups"]["A"]
                    result["regular_volume_check"] = {s: rows[s]["relative_regular"] for s in names}
                    result["volume_threshold_changes"] = [
                        s for s in names if rows[s]["relative_regular"] is not None
                        and (rows[s]["relative_regular"] >= 1.5) != (s in result["review"]["groups"]["B"])]
                if result["regular_ratios"] < len(rows):
                    result["errors"]["core_gaps"] = sorted(k for k, v in rows.items() if v["relative_regular"] is None)
            except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
                result["errors"]["sessions"] = str(exc)[:220]
            if "regular_volume_check" in result:
                try:
                    ratios = closing_check(day, names, segments, calendar, market, output)
                    result["regular_with_closing_print"] = ratios
                    result["threshold_changes_with_closing_print"] = [
                        s for s, ratio in ratios.items() if ratio is not None
                        and (ratio >= 1.5) != (s in result["review"]["groups"]["B"])]
                    gaps = [s for s, ratio in ratios.items() if ratio is None]
                    if gaps:
                        result["errors"]["closing_print_gaps"] = gaps
                except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
                    result["errors"]["closing_print"] = str(exc)[:220]
        try:
            study = compare_periods(local, day, output)
            result["after"] = study["kline"]["after"]
            result["h4_after"] = study["overnight_factor"]["after"]
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            result["errors"]["comparison"] = str(exc)[:220]
        result["status"] = "partial" if result["errors"] else "checked"
        replace_json(output / mode / (str(day) + ".json"), result)
        return result


def _night_failure(local, now, error):
    """Keep exceptions out of the business archive and never persist provider details."""
    from urllib.error import HTTPError
    if isinstance(error, HTTPError) and error.code in (401, 403):
        reason = "auth_rejected"
    elif isinstance(error, FileNotFoundError):
        reason = "missing_input"
    elif isinstance(error, (ValueError, TypeError, KeyError, IndexError)):
        reason = "verification_failed"
    elif isinstance(error, HTTPError):
        reason = "market_error"
    else:
        reason = "unexpected_error"
    proof = dict(mode="night", status="failed", observed_at=now.isoformat(), reason=reason)
    path = local / "extended-session-watch/failures" / str(now.date()) / (now.strftime(STAMP) + ".json")
    try:
        if path.resolve() != path:
            raise ValueError("unexpected path")
        publish_json(path, proof)
    except (OSError, ValueError, RuntimeError):
        return dict(proof, diagnostic_saved=False)
    return dict(proof, diagnostic_saved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["close", "night", "study", "pair-check", "exposure-check"])
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--day")
    parser.add_argument("--close", choices=("13:00", "16:00"))
    args = parser.parse_args()
    if args.mode in ("pair-check", "exposure-check"):
        from datetime import date
        if args.mode == "pair-check":
            from .pair_exposure import readback
        else:
            from .risk import exposure_summary as readback
        if not args.day or not args.close:
            parser.error("a trading date and verified close are required")
        result = readback(args.local.resolve(), date.fromisoformat(args.day), time.fromisoformat(args.close))
        print(json.dumps(result, allow_nan=False))
        return 0 if result["status"] == "verified" else 2
    if args.day or args.close:
        parser.error("scheduled windows use the live clock")
    local, now = args.local.resolve(), datetime.now(ET)
    try:
        result = run(args.mode, local, now, clock=lambda: datetime.now(ET))
    except Exception as exc:
        if args.mode != "night":
            raise
        print(json.dumps(_night_failure(local, now, exc)))
        return 3
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    if result["status"] in ("outside_window", "uncertain"):
        return 3
    return 2 if result["status"] == "partial" else 0


if __name__ == "__main__":
    sys.exit(main())
