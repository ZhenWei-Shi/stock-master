"""Read-only diagnostics for the forward earnings registry and indicative study."""
from bisect import bisect_left
from datetime import date, timedelta

from .event_integrity import FIELDS, PRIOR, STAGES, validate_study
from .event_quotes import SOURCE, stamp

# First scheduled observation of this feed. Never infer this from the oldest surviving file.
SOURCE_START = date(2026, 12, 15)


def _calendar(registry, day, alerts):
    from .event_lab import ENTRY_SESSIONS, LOOKAHEAD_SESSIONS, sessions_between
    calendar = registry["calendar"]
    checked = registry.get("calendar_checked", {})
    universe = set(registry.get("calendar_universe", ())) | set(checked)
    errors = registry.get("calendar_errors", {})
    needed = {e["ticker"] for e in registry["events"].values()
              if not e.get("cancelled") and e["exit"] >= str(day)}
    missing = sorted((universe - calendar.keys()) | {t for t in needed if not calendar.get(t)})
    if missing or not calendar or not any(calendar.values()):
        alerts.append({"kind": "incomplete_calendar", "symbols": missing})
    unchecked = set(registry.get("calendar_universe", ())) - checked.keys()
    if unchecked:
        alerts.append({"kind": "calendar_check_required", "symbols": sorted(unchecked)})
    if errors:
        alerts.append({"kind": "calendar_refresh_failed", "symbols": sorted(errors)})
    dates = {t: date.fromisoformat(row["date"]) for t, row in calendar.items()
             if row and row.get("timing") in ("AMC", "BMO") and row["date"] >= str(day)}
    # The source can list next year's events while today's registration window is still empty.
    end = max([day + timedelta(days=40), *dates.values()])
    if end > day + timedelta(days=730):
        raise ValueError("unexpected earnings calendar range")
    sessions = sessions_between(day - timedelta(days=45), end + timedelta(days=10))
    horizon = sessions[bisect_left(sessions, day) + LOOKAHEAD_SESSIONS]
    plans = []
    for key, ev in registry["events"].items():
        if ev.get("cancelled") or ev["entry"] < str(day):
            continue
        row = calendar.get(ev["ticker"]) or {}
        if row.get("date") != ev["event_date"] or row.get("timing") != ev["timing"]:
            alerts.append({"kind": "registration_calendar_conflict", "key": key})
    for ticker, event in sorted(dates.items(), key=lambda item: (item[1], item[0])):
        i = bisect_left(sessions, event)
        entry = sessions[i - 1 - ENTRY_SESSIONS]
        key = ticker + "_" + str(event)
        scheduled = registry["events"].get(key)
        if entry < day and (scheduled or entry < SOURCE_START):
            continue
        opens = sessions[i - LOOKAHEAD_SESSIONS]
        deadline = sessions[i - 2 - ENTRY_SESSIONS]
        status = "watch" if event > horizon else "unregistered"
        if scheduled:
            status = "registered"
            if (scheduled.get("cancelled") or scheduled["entry"] != str(entry)
                    or scheduled["timing"] != calendar[ticker]["timing"]
                    or scheduled["registered"] >= str(entry)):
                status = "invalid_registration"
        if status in ("unregistered", "invalid_registration"):
            alerts.append({"kind": status, "key": key, "deadline": str(deadline)})
        when = checked.get(ticker) or registry.get("calendar_updated")
        if entry > day and day >= sessions[i - 3 - ENTRY_SESSIONS]:
            alerts.append({"kind": "entry_soon", "key": key, "date": str(entry), "status": status})
        if event <= horizon and (ticker in errors or not when or
                                 not 0 <= (day - stamp(when).date()).days <= 7):
            alerts.append({"kind": "calendar_check_required", "key": key})
        if entry > day:
            plans.append(dict(key=key, entry=str(entry), exit=str(sessions[i-1]), opens=str(opens),
                              deadline=str(deadline), status=status))
    # Keep all imminent entries and the entire next batch, including ties.
    if plans:
        plans = [r for r in plans if r["entry"] == plans[0]["entry"] or r["opens"] <= str(day)]
    return plans


def _obligations(registry, study, day, start, alerts):
    from .event_lab import schedule_for
    structural, missed, pending, prior_blocked = [], [], [], []
    counts = {"h1": 0, "h2": 0, "h3": 0}
    pairs = {stage + "_" + name: 0 for stage, names in STAGES.items() for name in names}
    completed, due = set(), set()
    for key, ev in registry["events"].items():
        if ev.get("cancelled"):
            continue
        if not ev.get("post"):
            raise ValueError("incomplete forward registration")
        if ev["post"] < start:
            continue
        record = study["events"].get(key, {})
        if record.get("cancelled"):
            continue
        if (any(not ev.get(k) for k in FIELDS) or ev["timing"] not in ("BMO", "AMC")
                or key != ev["ticker"] + "_" + ev["event_date"]):
            raise ValueError("invalid earnings registration")
        if record and any(record[k] != ev[k] for k in FIELDS):
            raise ValueError("registration differs from frozen observation")
        expected = schedule_for(date.fromisoformat(ev["event_date"]), ev["timing"])
        if any(ev[k] != str(v) for k, v in expected.items()):
            raise ValueError("registered schedule mismatch")
        snaps = record.get("snapshots", {})
        for stage, names in STAGES.items():
            scheduled = ev[stage]
            if scheduled < start:
                continue
            if scheduled == day:
                due.add(key + ":" + stage)
            for name in names:
                item = dict(key=key, stage=stage, leg=name, date=scheduled)
                prior = PRIOR.get((stage, name))
                if prior and not snaps.get(prior, {}).get(name) and ev[prior] <= day:
                    if ev[prior] < start:
                        structural.append(dict(item, missing=prior, missing_date=ev[prior]))
                    else:
                        prior_blocked.append(dict(item, missing=prior, missing_date=ev[prior]))
                    continue
                if scheduled > day:
                    pending.append(item)
                    continue
                if not snaps.get(stage, {}).get(name):
                    late = ev["registered"] >= scheduled
                    reason = "late_registration" if late else "missing_observation"
                    missed.append(dict(item, reason=reason))
                    if day in (scheduled, ev["registered"]):
                        alerts.append(dict(item, kind=reason))
                    continue
                if scheduled == day:
                    completed.add(key + ":" + stage)
                    pairs[stage + "_" + name] += 1
                if prior:
                    for test in (("h1",) if name == "h1" else ("h2", "h3")):
                        counts[test] += 1
    return dict(structural_gaps=structural, missed=missed, pending=pending, prior_blocked=prior_blocked,
                valid_results=counts), due, completed, pairs


def coverage(registry, study, day):
    """Evaluate after the daily collection window without modifying either ledger."""
    validate_study(study)
    if any(date.fromisoformat(d) < SOURCE_START for d in study["days"]):
        raise ValueError("observation predates source activation")
    if study["events"].keys() - registry["events"].keys():
        raise ValueError("missing original registration")
    as_of = str(day)
    alerts = []
    plans = _calendar(registry, day, alerts)
    report, due, completed, pairs = _obligations(registry, study, as_of, str(SOURCE_START), alerts)
    row = study["days"].get(as_of)
    affected = [x for x in report["structural_gaps"] if x["date"] == as_of]
    # Only downgrade the specific dependency error. Retain clock, calendar and feed failures.
    expected = {}
    for item in affected:
        reason = "missing_same_source_" + item["missing"]
        expected[item["key"] + ":" + item["stage"]] = (
            reason if item["stage"] == "post" else {item["leg"]: reason})
    if not row:
        status = "no_receipt"
        alerts.append({"kind": status, "date": as_of})
    elif (any(x["date"] == as_of for x in report["missed"] + report["prior_blocked"])
          or row["issues"] != expected
          or len(due) != row["due"] or completed != set(row["snapshots"])):
        status = "partial" if completed else "blocked"
    elif affected:
        status = "captured_with_prior_gap" if completed else "prior_gap_only"
    else:
        status = "captured" if completed else "no_due_events"
    today = dict(status=status, raw_status=row["status"] if row else None,
                 captured=len(row["snapshots"]) if row else 0, due=len(due),
                 valid_stages=len(completed), valid_pairs=pairs)
    return dict(source=SOURCE, source_start=str(SOURCE_START), as_of=as_of, today=today,
                next_entries=plans, alerts=alerts, **report)


def describe(info):
    today = info["today"]
    status = {"captured": "到期已采", "captured_with_prior_gap": "已采，前序缺失",
              "prior_gap_only": "前序缺失，无法配对", "no_due_events": "无到期",
              "partial": "部分漏采或校验失败", "blocked": "采集受阻", "no_receipt": "缺回执"}[today["status"]]
    counts = info["valid_results"]
    lines = [f"指示性报价 {info['as_of']} {status}，有效阶段 {today['valid_stages']}/{today['due']}，"
             f"H1/H2/H3 完整结果 {counts['h1']}/{counts['h2']}/{counts['h3']}",
             f"启用前缺口 {len(info['structural_gaps'])}，启用后漏采 {len(info['missed'])}，"
             f"后续待采 {len(info['pending'])}，前序阻断 {len(info['prior_blocked'])}。"]
    if info["pending"]:
        next_day = min(p["date"] for p in info["pending"])
        names = sorted({r["key"].rsplit("_", 1)[0] for r in info["pending"] if r["date"] == next_day})
        lines.append(f"下次待采 {next_day} {', '.join(names[:8])}")
    if info["next_entries"]:
        nearest = info["next_entries"][0]
        batch = [x for x in info["next_entries"] if x["entry"] == nearest["entry"]]
        labels = {"watch": "未到登记期", "registered": "已登记", "unregistered": "应登记未登记",
                  "invalid_registration": "登记无效"}
        names = [f"{x['key']}（{labels[x['status']]}）" for x in batch[:8]]
        lines.append(f"H1 候选 {', '.join(names)}，{nearest['entry']} 入场，登记期 "
                     f"{nearest['opens']} 至 {nearest['deadline']}。")
    if info["alerts"]:
        labels = {"unregistered": "应登记未登记", "invalid_registration": "登记信息异常",
                  "missing_observation": "漏采", "late_registration": "登记迟于要求",
                  "entry_soon": "临近入场", "incomplete_calendar": "日历覆盖不全",
                  "calendar_check_required": "日历待核", "calendar_refresh_failed": "日历刷新有缺口",
                  "registration_calendar_conflict": "登记与日历冲突", "no_receipt": "缺回执"}
        for note in info["alerts"][:6]:
            targets = note.get("symbols") or [note.get("key", "")]
            lines.append(labels[note["kind"]] + " " + "、".join(targets[:5]))
    return "\n".join(lines)
