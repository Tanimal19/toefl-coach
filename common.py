"""Shared console, paths, and session saving."""
import json
from pathlib import Path

from rich.console import Console
from rich.theme import Theme

SESSIONS = Path(__file__).parent / "sessions"
DEBUG_LOG = Path(__file__).parent / "debug.log"

# Catppuccin Mocha palette, matching the Textual theme in main.py
console = Console(
    highlight=False,
    theme=Theme(
        {
            "accent": "#cba6f7",
            "good": "#a6e3a1",
            "warn": "#f9e2af",
            "bad": "#f38ba8",
            "table.header": "bold #cba6f7",
            "table.title": "bold #cba6f7",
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
