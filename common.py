"""Shared console, paths, and session saving."""
import json
from pathlib import Path

from rich.console import Console

SESSIONS = Path(__file__).parent / "sessions"
DEBUG_LOG = Path(__file__).parent / "debug.log"

console = Console(highlight=False)


def save_session(session: dict) -> None:
    SESSIONS.mkdir(exist_ok=True)
    ts = session["timestamp"]
    (SESSIONS / f"{ts}.json").write_text(
        json.dumps(session, indent=2, ensure_ascii=False)
    )
    console.print(f"\n[dim]💾 Saved to sessions/{ts}.json[/dim]")
