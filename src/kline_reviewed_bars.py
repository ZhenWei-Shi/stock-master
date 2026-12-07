"""Issuer OHLCV for two independently reviewed, inconsistent Yahoo daily bars."""
import math

import pandas as pd


# Opening price, low and close also have to match the issuer. The reported
# (bad) high is distinct from the verified issuer high in each entry.
REVIEWED = {
    "V": (430.91, {
        "symbol": "V", "currency": "USD", "session_end": "2026-11-30T16:00:00-05:00",
        "observed_utc": "2026-12-01T00:37:53+00:00", "open": 431.00, "high": 431.00,
        "low": 425.81, "close": 428.75, "volume": 13703144,
        "url": "https://investor.visa.com/stock-information/quote-chart/default.aspx",
    }),
    "LMT": (626.92, {
        "symbol": "LMT", "currency": "USD", "session_end": "2026-12-07T16:00:00-05:00",
        "observed_utc": "2026-12-07T23:38:04.787862+00:00", "open": 627.00, "high": 627.00,
        "low": 613.52, "close": 618.24, "volume": 749949,
        "url": ("https://investors.lockheedmartin.com/stock-information/historical-price-lookup?"
                "8c7bdd83-a726-4a84-b969-494be2477e47%5BLMT%5D%5Bdate_month%5D=12&"
                "8c7bdd83-a726-4a84-b969-494be2477e47%5BLMT%5D%5Bdate_day%5D=7&"
                "8c7bdd83-a726-4a84-b969-494be2477e47%5BLMT%5D%5Bdate_year%5D=2026"),
    }),
}


def apply_reviewed_bar(symbol, panel):
    """Correct the matching row in this fresh per-symbol frame before normal validation."""
    if symbol not in REVIEWED:
        return None
    rejected_high, issuer = REVIEWED[symbol]
    day = pd.Timestamp(issuer["session_end"]).tz_localize(None).normalize()
    matches = panel.index[panel.date == day]
    if len(matches) != 1:  # Outside this history, or duplicates for the validator to reject.
        return None
    index = matches[0]
    row = panel.loc[index]
    if row["high"] >= row["open"]:
        return None  # Keep a valid provider revision, including its reported volume.
    expected = {field: issuer[field] for field in ("open", "high", "low", "close")}
    expected["high"] = rejected_high
    if (any(not math.isclose(row[k], value, rel_tol=0, abs_tol=0.0001) for k, value in expected.items())
            or row["dividend"] != 0 or row["split"] != 0
            or (panel.loc[panel.date > day, "split"] != 0).any()
            or not float(row["volume"]).is_integer() or row["volume"] <= 0):
        raise ValueError(f"{symbol} {day.date()} price units, actions or bad bar changed; new source review required")

    raw = {k: float(row[k]) for k in ("open", "high", "low", "close", "volume", "adj_close", "dividend", "split")}
    for key in ("open", "high", "low", "close", "volume"):
        panel.at[index, key] = issuer[key]
    return {"session": str(day.date()), "issuer_regular_session_ohlcv": issuer, "rejected_yahoo_row": raw,
            "retained_yahoo_fields": ["adj_close", "dividend", "split"],
            "reason": "Yahoo open exceeded reported high; used the issuer's full regular-session OHLCV."}
