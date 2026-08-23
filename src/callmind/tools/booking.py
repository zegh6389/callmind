from __future__ import annotations

import logging
import re
import uuid
from datetime import UTC, date, datetime

from .base import Tool, ToolResult

log = logging.getLogger("callmind.tools.booking")

REQUIRED = ("title", "date", "time", "caller_name")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^\d{2}:\d{2}$")
# Mucosal immunity: bound + sanitize free-text params extracted from speech
# before they enter history/persistence (length caps, no control chars).
_MAX_TEXT_LEN = 120
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _sanitize_text(value: object, max_len: int = _MAX_TEXT_LEN) -> str:
    text = _CTRL_CHARS_RE.sub("", str(value or "")).strip()
    return text[:max_len]


class BookingTool(Tool):
    name = "booking.create_event"
    description = "Create a calendar event for the caller."

    async def run(
        self,
        params: dict,
        *,
        call_id: str,
        business_id: str,
        caller_phone: str | None = None,
    ) -> ToolResult:
        params = {
            "title": _sanitize_text(params.get("title")),
            "date": str(params.get("date") or "").strip(),
            "time": str(params.get("time") or "").strip(),
            "caller_name": _sanitize_text(params.get("caller_name")),
        }
        missing = [k for k in REQUIRED if not params.get(k)]
        if missing:
            return ToolResult(
                success=False,
                summary="",
                error=f"missing required field(s): {', '.join(missing)}",
                code="missing_params",
            )
        date_str = str(params["date"]).strip()
        time_str = str(params["time"]).strip()
        if not _DATE_RE.match(date_str):
            return ToolResult(success=False, summary="", error="date must be YYYY-MM-DD", code="invalid_input")
        if not _TIME_RE.match(time_str):
            return ToolResult(success=False, summary="", error="time must be HH:MM", code="invalid_input")
        try:
            d = date.fromisoformat(date_str)
            hh, mm = (int(x) for x in time_str.split(":"))
            # replace() raises ValueError for out-of-range hour/minute.
            start = datetime.combine(d, datetime.min.time()).replace(hour=hh, minute=mm)
        except ValueError as e:
            return ToolResult(success=False, summary="", error=f"invalid date/time: {e}", code="invalid_input")
        if d < datetime.now(UTC).date():
            return ToolResult(success=False, summary="", error="booking date is in the past", code="invalid_input")

        event_id = uuid.uuid4().hex[:12]
        self._persist(
            event_id=event_id,
            business_id=business_id,
            call_id=call_id,
            caller_phone=caller_phone,
            title=params["title"],
            caller_name=params["caller_name"],
            date_str=date_str,
            time_str=time_str,
            start_iso=start.isoformat(),
        )
        summary = f"Booked {params['title']} for {params['caller_name']} on {date_str} at {time_str}."
        return ToolResult(
            success=True,
            summary=summary,
            data={
                "event_id": event_id,
                "start": start.isoformat(),
                "title": params["title"],
                "caller_name": params["caller_name"],
            },
        )

    def _persist(
        self,
        *,
        event_id: str,
        business_id: str,
        call_id: str,
        caller_phone: str | None,
        title: str,
        caller_name: str,
        date_str: str,
        time_str: str,
        start_iso: str,
    ) -> None:
        """Durable record so a booking is provable after the call ends.

        Until a real calendar API lands, this is the artifact of truth — the
        confirmation spoken to the caller must correspond to a stored row.
        """
        import sqlite3
        import time as _time

        from ..config import get_settings

        db_path = get_settings().memory_db_path
        try:
            conn = sqlite3.connect(db_path)
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS bookings (
                        event_id TEXT PRIMARY KEY,
                        business_id TEXT NOT NULL,
                        call_id TEXT NOT NULL,
                        caller_phone TEXT,
                        title TEXT NOT NULL,
                        caller_name TEXT NOT NULL,
                        start_at TEXT NOT NULL,
                        created_at REAL NOT NULL
                    )
                    """,
                )
                conn.execute(
                    "INSERT INTO bookings(event_id, business_id, call_id, caller_phone,"
                    " title, caller_name, start_at, created_at) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        event_id,
                        business_id,
                        call_id,
                        caller_phone,
                        title,
                        caller_name,
                        f"{date_str}T{time_str}",
                        _time.time(),
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception:
            # A booking that can't be persisted must not be confirmed to the
            # caller — fail the tool so the session doesn't promise what has
            # no record.
            log.exception("booking.persist failed event_id=%s", event_id)
            raise