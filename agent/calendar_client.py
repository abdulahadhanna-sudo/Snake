"""iCloud CalDAV client for events (VEVENT) and reminders (VTODO)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, time
from typing import Iterable
from zoneinfo import ZoneInfo

import caldav
from icalendar import Calendar as ICal, Event as IEvent, Todo as ITodo


@dataclass
class EventDTO:
    uid: str
    title: str
    start: datetime
    end: datetime
    location: str | None
    notes: str | None
    calendar: str

    def to_dict(self) -> dict:
        return {
            "uid": self.uid,
            "title": self.title,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "location": self.location,
            "notes": self.notes,
            "calendar": self.calendar,
        }


class ICloudClient:
    def __init__(
        self,
        url: str,
        username: str,
        app_password: str,
        default_calendar: str,
        default_reminder_list: str,
        tz: str,
    ) -> None:
        self._client = caldav.DAVClient(url=url, username=username, password=app_password)
        self._principal = self._client.principal()
        self.default_calendar_name = default_calendar
        self.default_reminder_list_name = default_reminder_list
        self.tz = ZoneInfo(tz)

    # ---- calendar lookup -------------------------------------------------

    def _calendar(self, name: str | None) -> caldav.Calendar:
        target = name or self.default_calendar_name
        for cal in self._principal.calendars():
            if cal.name == target:
                return cal
        raise ValueError(f"Calendar '{target}' not found in iCloud")

    def list_calendar_names(self) -> list[str]:
        return [c.name for c in self._principal.calendars() if c.name]

    # ---- events ----------------------------------------------------------

    def create_event(
        self,
        title: str,
        start: datetime,
        end: datetime,
        location: str | None = None,
        notes: str | None = None,
        calendar_name: str | None = None,
    ) -> EventDTO:
        cal = self._calendar(calendar_name)
        start = self._localize(start)
        end = self._localize(end)
        uid = f"{uuid.uuid4()}@snake-agent"

        ical = ICal()
        ical.add("prodid", "-//snake-agent//EN")
        ical.add("version", "2.0")
        ev = IEvent()
        ev.add("uid", uid)
        ev.add("summary", title)
        ev.add("dtstart", start)
        ev.add("dtend", end)
        ev.add("dtstamp", datetime.now(self.tz))
        if location:
            ev.add("location", location)
        if notes:
            ev.add("description", notes)
        ical.add_component(ev)

        cal.save_event(ical.to_ical().decode("utf-8"))
        return EventDTO(uid, title, start, end, location, notes, cal.name or "")

    def list_events(
        self,
        start: datetime,
        end: datetime,
        calendar_names: Iterable[str] | None = None,
    ) -> list[EventDTO]:
        start = self._localize(start)
        end = self._localize(end)
        results: list[EventDTO] = []
        cals = (
            [self._calendar(n) for n in calendar_names]
            if calendar_names
            else self._principal.calendars()
        )
        for cal in cals:
            try:
                fetched = cal.search(start=start, end=end, event=True, expand=True)
            except Exception:
                continue
            for item in fetched:
                results.extend(self._parse_events(item, cal.name or ""))
        results.sort(key=lambda e: e.start)
        return results

    def _parse_events(self, item: caldav.CalendarObjectResource, cal_name: str) -> list[EventDTO]:
        out: list[EventDTO] = []
        ical = ICal.from_ical(item.data)
        for comp in ical.walk("VEVENT"):
            dtstart = comp.get("DTSTART")
            dtend = comp.get("DTEND")
            if not dtstart or not dtend:
                continue
            start = self._to_aware(dtstart.dt)
            end = self._to_aware(dtend.dt)
            out.append(
                EventDTO(
                    uid=str(comp.get("UID", "")),
                    title=str(comp.get("SUMMARY", "")),
                    start=start,
                    end=end,
                    location=str(comp.get("LOCATION")) if comp.get("LOCATION") else None,
                    notes=str(comp.get("DESCRIPTION")) if comp.get("DESCRIPTION") else None,
                    calendar=cal_name,
                )
            )
        return out

    # ---- reminders / todos ----------------------------------------------

    def add_reminder(
        self,
        title: str,
        due: datetime | None = None,
        notes: str | None = None,
        list_name: str | None = None,
    ) -> dict:
        cal = self._calendar(list_name or self.default_reminder_list_name)
        uid = f"{uuid.uuid4()}@snake-agent"

        ical = ICal()
        ical.add("prodid", "-//snake-agent//EN")
        ical.add("version", "2.0")
        todo = ITodo()
        todo.add("uid", uid)
        todo.add("summary", title)
        todo.add("dtstamp", datetime.now(self.tz))
        if due:
            todo.add("due", self._localize(due))
        if notes:
            todo.add("description", notes)
        ical.add_component(todo)
        cal.save_todo(ical.to_ical().decode("utf-8"))
        return {"uid": uid, "title": title, "list": cal.name or ""}

    # ---- free/busy ------------------------------------------------------

    def find_free_slots(
        self,
        date: datetime,
        duration_minutes: int,
        between: tuple[time, time] = (time(9, 0), time(18, 0)),
    ) -> list[dict]:
        day_start = datetime.combine(date.date(), between[0], tzinfo=self.tz)
        day_end = datetime.combine(date.date(), between[1], tzinfo=self.tz)
        events = [e for e in self.list_events(day_start, day_end) if e.end > day_start and e.start < day_end]
        events.sort(key=lambda e: e.start)

        slots: list[tuple[datetime, datetime]] = []
        cursor = day_start
        for ev in events:
            if ev.start > cursor:
                slots.append((cursor, min(ev.start, day_end)))
            cursor = max(cursor, ev.end)
        if cursor < day_end:
            slots.append((cursor, day_end))

        need = timedelta(minutes=duration_minutes)
        return [
            {"start": s.isoformat(), "end": e.isoformat(), "minutes": int((e - s).total_seconds() / 60)}
            for s, e in slots
            if e - s >= need
        ]

    # ---- helpers --------------------------------------------------------

    def _localize(self, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=self.tz)
        return dt

    def _to_aware(self, dt) -> datetime:
        # icalendar may hand back date-only or naive datetime
        if isinstance(dt, datetime):
            return dt if dt.tzinfo else dt.replace(tzinfo=self.tz)
        return datetime.combine(dt, time(0, 0), tzinfo=self.tz)
