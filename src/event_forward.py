"""Separate, append-only observations for the 15:50 ET indicative earnings study."""
import json
import os
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

from .event_integrity import FIELDS, STAGES, validate_study
from .event_quotes import ET, SOURCE, Reader, Unavailable, check_pair, in_window, stamp, validate_times
from .factor_lab.publication import replace_json


@contextmanager
def study_lock(folder):
    """One writer for both files. OS releases the lock on crash or timeout."""
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / ".event_lab.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_NB | fcntl.LOCK_EX)
        yield


def load_study(path):
    if not path.exists():
        return {"source": SOURCE, "events": {}, "days": {}}
    state = json.loads(path.read_text(encoding="utf8"))
    if (state.get("source") != SOURCE or not isinstance(state.get("events"), dict)
            or not isinstance(state.get("days"), dict)):
        raise ValueError("unrecognized indicative ledger")
    validate_study(state)
    return state


def clock():
    return datetime.now(ET)


def diagnostic(err):
    return str(err) if isinstance(err, Unavailable) else type(err).__name__


def checked_event(study, key, ev, stage, registry, today):
    from .event_lab import schedule_for
    t = ev["ticker"]
    if (ev["timing"] not in ("BMO", "AMC") or key != t + "_" + ev["event_date"]
            or date.fromisoformat(ev["registered"]) >= today):
        raise Unavailable("no_prior_registration")
    if stage != "post":
        cal = registry["calendar"].get(t) or {}
        if cal.get("date") != ev["event_date"] or cal.get("timing") != ev["timing"]:
            raise Unavailable("calendar_changed_or_unknown")
        checked = registry.get("calendar_checked", {}).get(t) or registry.get("calendar_updated")
        if not checked or not timedelta(0) <= clock() - stamp(checked) <= timedelta(days=7):
            raise Unavailable("calendar_stale")
    rule = schedule_for(date.fromisoformat(ev["event_date"]), ev["timing"])
    if any(str(rule[k]) != ev[k] for k in STAGES):
        raise Unavailable("schedule_changed")
    fields = {k: ev[k] for k in FIELDS}
    record = study["events"].get(key, dict(fields, snapshots={}))
    if record.get("cancelled") or any(record[k] != value for k, value in fields.items()):
        raise Unavailable("changed_or_cancelled_registration")
    if stage in record["snapshots"]:
        raise Unavailable("stage_already_published")
    return {**record, "snapshots": record["snapshots"].copy()}


def sample(record, stage, api, today):
    """Freeze one pair per hypothesis. An H1 gap must not invalidate a usable H2/H3 entry."""
    from .event_lab import event_results
    previous = record["snapshots"]
    if stage == "post" and not previous.get("exit", {}).get("h23"):
        raise Unavailable("missing_same_source_exit")
    if not in_window(clock(), today):
        raise Unavailable("outside_sampling_window")
    spot = api.spot(record["ticker"])
    validate_times([stamp(spot["time"])], clock())
    snap = dict(source=SOURCE, spot=spot, issues={})
    requests = {"entry": {"h1": None}, "exit": {"h23": None, "h1": "entry"},
                "post": {"h23": "exit"}}[stage]
    for name, previous_stage in requests.items():
        try:
            if previous_stage is None:
                pair = api.select(record["ticker"], spot, date.fromisoformat(record["post"]))
            else:
                prior = previous.get(previous_stage, {}).get(name)
                if not prior:
                    raise Unavailable("missing_same_source_" + previous_stage)
                pair = prior["contract"]
            observation = api.quote(pair, spot)
            check_pair(observation, spot, clock())
            snap[name] = observation
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            snap["issues"][name] = diagnostic(exc)
    observed = clock()
    if not in_window(observed, today):
        raise Unavailable("sampling_overrun")
    if any(name in snap for name in requests):
        snap["at"] = observed.isoformat()
        previous[stage] = snap
        record["results"] = event_results(record)
    return snap


def collect(path: Path, calendar_state, today: date, client=Reader):
    study = load_study(path)
    day = today.isoformat()
    if day in study["days"]:
        return study["days"][day]
    due = [(key, ev, stage) for key, ev in calendar_state["events"].items()
           if not ev.get("cancelled") for stage in STAGES if ev.get(stage) == day]
    report = dict(date=day, source=SOURCE, due=len(due), snapshots=[], issues={})
    if not in_window(clock(), today):
        raise Unavailable("outside_sampling_window")
    api = None
    try:
        api = client()
        api.check_clock(today)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        api = None
        report["issues"]["clock"] = diagnostic(exc)
    if api is not None:
        for key, ev, stage in due:
            identity = key + ":" + stage
            try:
                record = checked_event(study, key, ev, stage, calendar_state, today)
                snap = sample(record, stage, api, today)
                if snap["issues"]:
                    report["issues"][identity] = snap["issues"]
                if stage in record["snapshots"]:
                    study["events"][key] = record
                    report["snapshots"].append(identity)
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                report["issues"][identity] = diagnostic(exc)
    report["observed"] = clock().isoformat()
    report["status"] = ("partial" if report["snapshots"] else "blocked") if report["issues"] else (
        "captured" if due else "no_due_events")
    study["days"][day] = report
    # A new raw receipt invalidates yesterday's derived summary until the calendar refresh finishes.
    study.pop("coverage", None)
    validate_study(study)
    replace_json(path, study)
    return report


def reconcile(path, registry, today=None):
    """Exclude rescheduled events even if the calendar refreshed after this day's quotes."""
    study = load_study(path)
    changed = False
    for key, record in study["events"].items():
        source = registry["events"].get(key)
        if record.get("cancelled"):
            continue
        cal = registry["calendar"].get(record["ticker"]) or {}
        moved = (cal.get("date") == record["event_date"] and
                 cal.get("timing") in {"BMO", "AMC"} and cal["timing"] != record["timing"])
        if not source or source.get("cancelled") or moved:
            record["cancelled"] = "registration_changed"
            record["results"] = {}
            changed = True
    if today is not None:
        from .event_coverage import coverage
        study["coverage"] = coverage(registry, study, today)
        changed = True
    elif changed:
        study.pop("coverage", None)
    if changed:
        replace_json(path, study)
    return study.get("coverage")


def summary(path, registry=None):
    study = load_study(path)
    reports = study["days"]
    if registry is not None:
        from .event_coverage import coverage, describe
        from .event_lab import sessions_between
        from datetime import time
        now = clock()
        day = now.date()
        if now.time() < time(15, 55) and day.isoformat() not in reports:
            day -= timedelta(days=1)
        as_of = sessions_between(day - timedelta(days=14), day)[-1]
        return describe(coverage(registry, study, as_of))
    if not reports:
        return "独立指示性报价尚无回执"
    latest = reports[max(reports)]
    results = [ev["results"] for ev in study["events"].values() if not ev.get("cancelled")]
    counts = [sum(all(r.get(k) is not None for k in fields) for r in results)
              for fields in (("h1_ret",), ("implied_move", "realized_move"), ("h3_ret",))]
    return (f"独立指示性报价 {SOURCE}  {latest['date']} {latest['status']}  "
            f"阶段记录 {len(latest['snapshots'])}/{latest['due']}，"
            f"H1/H2/H3 有效结果 {counts[0]}/{counts[1]}/{counts[2]}。与旧样本分列。")
