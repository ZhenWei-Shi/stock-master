"""Alpaca regular-session gate shared by paper orders and their shadow samples."""
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from math import isfinite

import pytz

ET = pytz.timezone("America/New_York")
# Strategy symbols listed at https://www.nasdaqtrader.com/Trader.aspx?id=optionshours
LATE_CLOSE_ETFS = frozenset(("SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLK", "XLV", "GLD", "TLT"))


def utc_now():
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Session:
    close: datetime | None = None
    reason: str = "常规交易时段已结束"
    late_start: datetime | None = None

    @property
    def active(self):
        return self.close is not None and utc_now() < self.close

    def permits_spread(self, trade, quotes):
        """In the early-close tail, verify contract eligibility and both current leg quotes."""
        if self.late_start is None:
            return self.active
        underlying = trade["underlying"]
        if underlying not in LATE_CLOSE_ETFS:
            return False
        now = utc_now()
        for leg in (trade["short_sym"], trade["long_sym"]):
            if leg[:-15] != underlying:
                return False
            quote = quotes.get(leg) or {}
            bid, ask = quote.get("bid"), quote.get("ask")
            if not all(type(x) in (int, float) and isfinite(x) for x in (bid, ask)):
                return False
            if not 0 < bid <= ask:
                return False
            stamp = quote.get("quote_at")
            if not isinstance(stamp, datetime) or stamp.utcoffset() is None:
                return False
            if not self.late_start < stamp <= now < self.close or now - stamp > timedelta(seconds=90):
                return False
        return True


def regular_session(client, expected_day: date | None = None, *, option_guard=False) -> Session:
    try:
        clock = client.get_clock()
    except Exception:
        return Session(reason="Alpaca时钟读取失败，跳过")
    is_open = getattr(clock, "is_open", None)
    if type(is_open) is not bool or (not is_open and not option_guard):
        return Session(reason="Alpaca未确认常规交易时段开放，跳过")
    stamp = getattr(clock, "timestamp", None)
    close = getattr(clock, "next_close", None)
    if not all(isinstance(t, datetime) and t.utcoffset() is not None for t in (stamp, close)):
        return Session(reason="Alpaca时钟缺少有效时间，跳过")
    now = utc_now()
    day = now.astimezone(ET).date()
    if (abs(now - stamp) > timedelta(seconds=90) or day != stamp.astimezone(ET).date()
            or (expected_day is not None and day != expected_day) or max(now, stamp) >= close):
        return Session(reason="Alpaca时钟过期或交易日期不符，跳过")
    if is_open:
        return Session(close=close) if close.astimezone(ET).date() == day else Session()
    # Only the pre-existing 13:05 guard can need a late session. Do not add an after-hours schedule.
    early_close = ET.localize(datetime.combine(day, time(13)))
    late_close = early_close + timedelta(minutes=15)
    if not early_close <= min(now, stamp) <= max(now, stamp) < late_close:
        return Session()
    from alpaca.trading.requests import GetCalendarRequest
    try:
        periods = client.get_calendar(GetCalendarRequest(start=day, end=day))
    except Exception:
        return Session(reason="Alpaca提前收盘日历读取失败，跳过")
    if not isinstance(periods, list) or len(periods) != 1 or getattr(periods[0], "date", None) != day:
        return Session()
    equity_close = getattr(periods[0], "close", None)
    if not isinstance(equity_close, datetime):
        return Session()
    equity_close = ET.localize(equity_close) if equity_close.utcoffset() is None else equity_close
    if equity_close != early_close or close.astimezone(ET).date() <= day:
        return Session()
    return Session(close=late_close, late_start=early_close)
