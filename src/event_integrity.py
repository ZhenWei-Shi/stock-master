"""Validate frozen indicative observations before pairing or counting them."""
from datetime import date
from math import isclose

from .event_quotes import SOURCE, SYMBOL, check_pair, in_window, positive, stamp

STAGES = {"entry": ("h1",), "exit": ("h1", "h23"), "post": ("h23",)}
PRIOR = {("exit", "h1"): "entry", ("post", "h23"): "exit"}
FIELDS = ("ticker", "event_date", "timing", "registered", *STAGES)


def _check_leg_pair(record, stage, name, snap, observed):
    q = snap[name]
    pair = q["contract"]
    prior = PRIOR.get((stage, name))
    if prior and record["snapshots"].get(prior, {}).get(name, {}).get("contract") != pair:
        raise ValueError("unmatched same-source contract")
    expiry = date.fromisoformat(pair["expiry"])
    strike = positive(pair["strike"])
    if (expiry < date.fromisoformat(record["post"]) or not SYMBOL.fullmatch(record["ticker"])
            or not isclose(strike, round(strike, 3), rel_tol=0, abs_tol=1e-9)):
        raise ValueError("invalid contract terms")
    if (q.get("source", SOURCE) != SOURCE or snap["spot"].get("source", SOURCE) != SOURCE
            or q["spot"] != positive(snap["spot"]["price"])):
        raise ValueError("mixed quote source or underlying")
    check_pair(q, snap["spot"], observed)
    for side in ("call", "put"):
        code = f"{record['ticker']}{expiry:%y%m%d}{side[0].upper()}{round(strike * 1000):08d}"
        sizes = q[side + "_sizes"]
        if (code != pair[side] or len(sizes) != 2 or not all(positive(v) for v in sizes)
                or positive(q[side + "_bid"]) > positive(q[side + "_ask"])):
            raise ValueError("invalid frozen quote")
    for field in ("bid", "ask"):
        if q[field] != q["call_" + field] + q["put_" + field]:
            raise ValueError("changed frozen premium")
    if q["mid"] != (q["bid"] + q["ask"]) / 2:
        raise ValueError("changed frozen midpoint")


def validate_study(study):
    """Require both directions of the receipt-to-stage link, including cancelled observations."""
    from .event_lab import event_results
    if study["source"] != SOURCE:
        raise ValueError("incorrect study source")
    reported = set()
    for day, row in study["days"].items():
        at = stamp(row["observed"])
        names = row["snapshots"]
        if (row["source"] != SOURCE or row["date"] != day or str(at.date()) != day
                or not isinstance(names, list) or type(row["due"]) is not int
                or len(set(names)) != len(names) or not 0 <= len(names) <= row["due"]):
            raise ValueError("invalid indicative receipt")
        expected = ("partial" if names else "blocked") if row["issues"] else (
            "captured" if row["due"] else "no_due_events")
        if row["status"] != expected or (not row["issues"] and len(names) != row["due"]):
            raise ValueError("inconsistent indicative status")
        reported.update((day, item) for item in names)
    verified = set()
    for key, ev in study["events"].items():
        if key != ev["ticker"] + "_" + ev["event_date"] or ev.get("source", SOURCE) != SOURCE:
            raise ValueError("changed indicative identity")
        for stage, snap in ev["snapshots"].items():
            observed = stamp(snap["at"])
            day = ev[stage]
            pairs = [k for k in ("h1", "h23") if k in snap]
            if (not pairs or stage not in STAGES or not set(pairs) <= set(STAGES[stage])
                    or snap["source"] != SOURCE or not in_window(observed, date.fromisoformat(day))
                    or day <= ev["registered"] or day not in study["days"]
                    or observed > stamp(study["days"][day]["observed"])):
                raise ValueError("invalid indicative stage")
            for name in pairs:
                _check_leg_pair(ev, stage, name, snap, observed)
            verified.add((day, key + ":" + stage))
        if not ev.get("cancelled") and ev["results"] != event_results(ev):
            raise ValueError("unverified earnings results")
    if reported != verified:
        raise ValueError("missing or unbound indicative observation")
