"""Alpaca regular-session gate shared by paper orders and their shadow samples."""
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import pytz

ET = pytz.timezone("America/New_York")


def utc_now():
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Session:
    close: datetime | None = None
    reason: str = "常规交易时段已结束"

    @property
    def active(self):
        return self.close is not None and utc_now() < self.close


def regular_session(client, expected_day: date | None = None) -> Session:
    try:
        clock = client.get_clock()
    except Exception:
        return Session(reason="Alpaca时钟读取失败，跳过")
    if getattr(clock, "is_open", None) is not True:
        return Session(reason="Alpaca未确认常规交易时段开放，跳过")
    stamp = getattr(clock, "timestamp", None)
    close = getattr(clock, "next_close", None)
    if not all(isinstance(t, datetime) and t.utcoffset() is not None for t in (stamp, close)):
        return Session(reason="Alpaca时钟缺少有效时间，跳过")
    now = utc_now()
    day = now.astimezone(ET).date()
    if (abs(now - stamp) > timedelta(seconds=90)
            or day != stamp.astimezone(ET).date() or day != close.astimezone(ET).date()
            or (expected_day is not None and day != expected_day) or max(now, stamp) >= close):
        return Session(reason="Alpaca时钟过期或交易日期不符，跳过")
    return Session(close=close)
