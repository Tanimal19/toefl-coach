"""Shared console, paths, and session saving."""
import json
from pathlib import Path

from rich.console import Console
from rich.theme import Theme

SESSIONS = Path(__file__).parent / "sessions"
DEBUG_LOG = Path(__file__).parent / "debug.log"

# ANSI color names so everything follows the user's terminal palette,
# matching the ansi_color mode of the Textual app in main.py
console = Console(
    highlight=False,
    theme=Theme(
        {
            "accent": "magenta",
            "good": "green",
            "warn": "yellow",
            "bad": "red",
            "table.header": "bold magenta",
            "table.title": "bold magenta",
        }
    ),
)


def save_session(session: dict) -> None:
    SESSIONS.mkdir(exist_ok=True)
    ts = session["timestamp"]
    (SESSIONS / f"{ts}.json").write_text(
        json.dumps(session, indent=2, ensure_ascii=False)
    )
    console.print(f"\n[dim]💾 Saved to sessions/{ts}.json[/dim]")
