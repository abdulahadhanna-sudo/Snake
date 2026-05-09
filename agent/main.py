"""FastAPI webhook for the iOS Shortcut.

Run:
    pip install -r requirements.txt
    cp .env.example .env  # fill in keys
    uvicorn agent.main:app --host 0.0.0.0 --port 8000

Then expose to your phone with one of:
    ngrok http 8000
    cloudflared tunnel --url http://localhost:8000
    tailscale (if your phone is on the tailnet)
"""

from __future__ import annotations

import os

from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from .agent import CalendarAgent
from .calendar_client import ICloudClient

load_dotenv()

app = FastAPI(title="Snake Calendar Agent")

_agent: CalendarAgent | None = None


def _get_agent() -> CalendarAgent:
    global _agent
    if _agent is not None:
        return _agent

    required = ["ANTHROPIC_API_KEY", "ICLOUD_USERNAME", "ICLOUD_APP_PASSWORD"]
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"Missing env vars: {', '.join(missing)}")

    ical = ICloudClient(
        url=os.environ.get("ICLOUD_CALDAV_URL", "https://caldav.icloud.com"),
        username=os.environ["ICLOUD_USERNAME"],
        app_password=os.environ["ICLOUD_APP_PASSWORD"],
        default_calendar=os.environ.get("DEFAULT_CALENDAR", "Home"),
        default_reminder_list=os.environ.get("DEFAULT_REMINDER_LIST", "Reminders"),
        tz=os.environ.get("DEFAULT_TIMEZONE", "America/Los_Angeles"),
    )
    _agent = CalendarAgent(Anthropic(), ical)
    return _agent


class AgentRequest(BaseModel):
    message: str


class AgentResponse(BaseModel):
    reply: str


def _check_auth(provided: str | None) -> None:
    expected = os.environ.get("AGENT_API_KEY") or ""
    if not expected:
        return
    if not provided or provided != expected:
        raise HTTPException(status_code=401, detail="Invalid agent key")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/agent", response_model=AgentResponse)
def agent_endpoint(
    body: AgentRequest,
    x_agent_key: str | None = Header(default=None, alias="X-Agent-Key"),
) -> AgentResponse:
    _check_auth(x_agent_key)
    result = _get_agent().run(body.message)
    return AgentResponse(reply=result["reply"])
