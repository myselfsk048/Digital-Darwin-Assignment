"""Helpers shared by the three MCP servers (DB access, time parsing, test-only fault injection)."""
import functools
import os
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")  # every id we accept; blocks odd input early


def now_ist() -> datetime:
    return datetime.now(IST)


def parse_ts(value) -> datetime | None:
    """ISO 8601 string -> timezone-aware datetime. A value without a zone is treated as IST."""
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"not an ISO 8601 timestamp: {value!r}")
    return dt if dt.tzinfo else dt.replace(tzinfo=IST)


def resolve_as_of(as_of) -> datetime:
    """as_of is the time of the request. Use the current time only if it is missing."""
    return parse_ts(as_of) or now_ist()


def tier_is_valid(valid_until, as_of: datetime) -> bool:
    """Membership is valid when tier_valid_until is on or after as_of.
    A date-only value (2026-12-31) is compared by calendar day in IST."""
    if valid_until in (None, ""):
        return False
    text = str(valid_until).strip()
    if len(text) == 10:
        return date.fromisoformat(text) >= as_of.astimezone(IST).date()
    return parse_ts(text) >= as_of


def check_id(value, label: str) -> str:
    if not isinstance(value, str) or not SAFE_ID.match(value):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def db_connect() -> sqlite3.Connection:
    """Read-only connection: the servers can never change customer data."""
    path = os.environ.get("DATA_DB")
    if not path or not Path(path).exists():
        raise FileNotFoundError(f"DATA_DB is not set or the file does not exist: {path!r}")
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# ---- test-only fault injection (off unless MCP_FAULT is set) -------------------------
# MCP_FAULT="orders_list:once"        fail the first call, then work (tests the retry)
# MCP_FAULT="orders_list:always"      fail every call (tests abstention)
# MCP_FAULT="orders_list:crash_once"  kill the server process once (needs MCP_FAULT_MARKER file path)
_fault_calls: dict[str, int] = {}


def maybe_fail(tool_name: str) -> None:
    spec = os.environ.get("MCP_FAULT", "")
    if ":" not in spec:
        return
    target, mode = spec.split(":", 1)
    if target != tool_name:
        return
    _fault_calls[tool_name] = _fault_calls.get(tool_name, 0) + 1
    if mode == "always" or (mode == "once" and _fault_calls[tool_name] == 1):
        raise RuntimeError(f"injected fault in {tool_name}")
    if mode == "crash_once":
        marker = Path(os.environ.get("MCP_FAULT_MARKER", "/tmp/mcp_fault_marker"))
        if not marker.exists():
            marker.write_text("crashed")
            os._exit(1)


def friendly_errors(fn):
    """Bad input (invalid id, bad timestamp) becomes {"error": ...} the calling agent can read and fix.
    Real faults (database down, crash) still raise, so the client's retry logic can handle them."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:
            return {"error": str(exc)}
    return wrapper
