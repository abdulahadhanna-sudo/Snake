"""Claude tool-use loop. Opus 4.7, adaptive thinking, manual loop."""

from __future__ import annotations

import json
from datetime import datetime, time, timedelta
from typing import Any

from anthropic import Anthropic

from .calendar_client import ICloudClient

MODEL = "claude-opus-4-7"
MAX_TOKENS = 8192
MAX_ITERATIONS = 10

TOOLS: list[dict[str, Any]] = [
    {
        "name": "create_event",
        "description": (
            "Create a calendar event in iCloud. Use ISO 8601 datetimes. "
            "If the user gives a relative time ('tomorrow at 3pm'), resolve "
            "it against the current time provided in the system prompt before calling."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "start": {"type": "string", "description": "ISO 8601 start, e.g. 2026-05-10T15:00:00"},
                "end": {"type": "string", "description": "ISO 8601 end"},
                "location": {"type": "string"},
                "notes": {"type": "string"},
                "calendar": {"type": "string", "description": "Optional iCloud calendar name"},
            },
            "required": ["title", "start", "end"],
        },
    },
    {
        "name": "list_events",
        "description": "List events on the user's iCloud calendars between two ISO datetimes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "start": {"type": "string"},
                "end": {"type": "string"},
                "calendars": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional. Restrict to these calendar names.",
                },
            },
            "required": ["start", "end"],
        },
    },
    {
        "name": "find_free_time",
        "description": "Find free slots on a given day between working hours, of at least the given duration.",
        "input_schema": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "ISO date, e.g. 2026-05-10"},
                "duration_minutes": {"type": "integer", "minimum": 5},
                "between_start": {"type": "string", "description": "HH:MM, defaults to 09:00"},
                "between_end": {"type": "string", "description": "HH:MM, defaults to 18:00"},
            },
            "required": ["date", "duration_minutes"],
        },
    },
    {
        "name": "add_reminder",
        "description": (
            "Add an item to an iCloud Reminders list. Use this for to-dos derived "
            "from events (e.g. 'prep slides for the 3pm meeting')."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "due": {"type": "string", "description": "Optional ISO 8601 due time"},
                "notes": {"type": "string"},
                "list": {"type": "string", "description": "Reminders list name"},
            },
            "required": ["title"],
        },
    },
]


def _system_prompt(now: datetime, calendar_names: list[str]) -> str:
    return (
        "You are the user's calendar agent. You manage their iCloud calendar and "
        "Reminders via tools.\n\n"
        f"Current local time: {now.isoformat()}\n"
        f"User timezone: {now.tzinfo}\n"
        f"Available calendars: {', '.join(calendar_names) or '(none discovered)'}\n\n"
        "Rules:\n"
        "- Always resolve relative times ('tomorrow', 'next Friday', 'in 2 hours') "
        "against the current local time above before calling a tool.\n"
        "- For 'lunch', 'coffee', 'meeting' with no duration, default to 60 minutes; "
        "for 'standup' or 'sync', default to 30.\n"
        "- When the user asks for their schedule or a summary, call list_events first.\n"
        "- When they ask you to plan a day or generate to-dos, list events for that "
        "day and add_reminder for each derived task. Be specific (e.g. "
        "'Review Q3 deck before 3pm sync', not 'prep for meeting').\n"
        "- Reply concisely. After tool calls, give the user a short confirmation, "
        "not a recap of what you did internally."
    )


class CalendarAgent:
    def __init__(self, client: Anthropic, ical: ICloudClient) -> None:
        self.client = client
        self.ical = ical

    def run(self, user_message: str, history: list[dict] | None = None) -> dict:
        now = datetime.now(self.ical.tz)
        calendars = self._safe_calendar_names()
        system = _system_prompt(now, calendars)

        messages: list[dict] = list(history or [])
        messages.append({"role": "user", "content": user_message})

        for _ in range(MAX_ITERATIONS):
            response = self.client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
                system=system,
                tools=TOOLS,
                messages=messages,
            )

            if response.stop_reason == "end_turn":
                messages.append({"role": "assistant", "content": response.content})
                return {
                    "reply": _extract_text(response.content),
                    "messages": messages,
                }

            if response.stop_reason != "tool_use":
                messages.append({"role": "assistant", "content": response.content})
                return {
                    "reply": _extract_text(response.content) or "(no response)",
                    "messages": messages,
                }

            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                output, is_error = self._dispatch(block.name, block.input)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(output, default=str),
                        "is_error": is_error,
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        return {"reply": "Hit max iterations — try again with a more specific request.", "messages": messages}

    def _dispatch(self, name: str, args: dict) -> tuple[Any, bool]:
        try:
            if name == "create_event":
                ev = self.ical.create_event(
                    title=args["title"],
                    start=_parse_dt(args["start"]),
                    end=_parse_dt(args["end"]),
                    location=args.get("location"),
                    notes=args.get("notes"),
                    calendar_name=args.get("calendar"),
                )
                return ev.to_dict(), False
            if name == "list_events":
                events = self.ical.list_events(
                    _parse_dt(args["start"]),
                    _parse_dt(args["end"]),
                    args.get("calendars"),
                )
                return [e.to_dict() for e in events], False
            if name == "find_free_time":
                between_start = _parse_time(args.get("between_start") or "09:00")
                between_end = _parse_time(args.get("between_end") or "18:00")
                slots = self.ical.find_free_slots(
                    _parse_dt(args["date"]),
                    int(args["duration_minutes"]),
                    (between_start, between_end),
                )
                return slots, False
            if name == "add_reminder":
                due = _parse_dt(args["due"]) if args.get("due") else None
                return self.ical.add_reminder(
                    title=args["title"],
                    due=due,
                    notes=args.get("notes"),
                    list_name=args.get("list"),
                ), False
            return f"Unknown tool: {name}", True
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}", True

    def _safe_calendar_names(self) -> list[str]:
        try:
            return self.ical.list_calendar_names()
        except Exception:
            return []


def _extract_text(content) -> str:
    parts = []
    for block in content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts).strip()


def _parse_dt(value: str) -> datetime:
    # Accept '2026-05-10', '2026-05-10T15:00', '2026-05-10T15:00:00-07:00'
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return datetime.fromisoformat(value + "T00:00:00")


def _parse_time(value: str) -> time:
    h, m = value.split(":")
    return time(int(h), int(m))
