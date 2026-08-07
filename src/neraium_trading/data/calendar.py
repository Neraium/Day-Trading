from __future__ import annotations

from datetime import date
from functools import cached_property

import exchange_calendars as xcals
import pandas as pd


class USEquityCalendar:
    """Official regular-session calendar for US equities (XNYS).

    Bar timestamps represent the beginning of a minute.  The session close is
    therefore exclusive: a normal session contains 09:30 through 15:59 ET.
    """

    name = "XNYS"
    timezone = "America/New_York"

    @cached_property
    def calendar(self):
        return xcals.get_calendar(self.name)

    def sessions(self, start: str | date, end: str | date) -> list[str]:
        return [value.strftime("%Y-%m-%d") for value in self.calendar.sessions_in_range(start, end)]

    def session_bounds(self, session: str | date) -> tuple[pd.Timestamp, pd.Timestamp]:
        label = pd.Timestamp(session)
        if not self.calendar.is_session(label):
            raise ValueError(f"{label.date().isoformat()} is not an XNYS trading session")
        return self.calendar.session_open(label), self.calendar.session_close(label)

    def expected_minutes(self, session: str | date) -> pd.DatetimeIndex:
        return self.calendar.session_minutes(pd.Timestamp(session))

    def completed_session_on_or_before(self, now: pd.Timestamp | None = None) -> str:
        current = pd.Timestamp.now(tz="UTC") if now is None else _utc(now)
        local_date = current.tz_convert(self.timezone).date().isoformat()
        label = self.calendar.date_to_session(local_date, direction="previous")
        if self.calendar.session_close(label) > current:
            label = self.calendar.previous_session(label)
        return label.strftime("%Y-%m-%d")

    def session_on_or_after(self, value: str | date) -> str:
        return self.calendar.date_to_session(value, direction="next").strftime("%Y-%m-%d")

    def regular_session_mask(self, timestamps: pd.Series) -> pd.Series:
        utc = pd.to_datetime(timestamps, utc=True)
        if utc.empty:
            return pd.Series([], index=timestamps.index, dtype=bool)
        local_dates = utc.dt.tz_convert(self.timezone).dt.strftime("%Y-%m-%d")
        start, end = local_dates.min(), local_dates.max()
        schedule = self.calendar.schedule.loc[start:end, ["open", "close"]].copy()
        bounds = {
            label.strftime("%Y-%m-%d"): (row["open"], row["close"])
            for label, row in schedule.iterrows()
        }
        result = []
        for timestamp, session_date in zip(utc, local_dates, strict=True):
            boundary = bounds.get(session_date)
            result.append(bool(boundary and boundary[0] <= timestamp < boundary[1]))
        return pd.Series(result, index=timestamps.index, dtype=bool)

    def session_date_for(self, timestamps: pd.Series) -> pd.Series:
        return pd.to_datetime(timestamps, utc=True).dt.tz_convert(self.timezone).dt.strftime("%Y-%m-%d")


def _utc(value: pd.Timestamp) -> pd.Timestamp:
    return value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")
