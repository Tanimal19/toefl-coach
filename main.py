"""TOEFL Coach: speaking and writing practice. `uv run main.py` for the
interactive TUI, or `practice`/`history` subcommands for scripted use."""

import argparse
import json
import os
import sys
import traceback
import warnings

from rich.table import Table
from textual.app import App
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import (
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
)

from pathlib import Path

from common import DEBUG_LOG, SESSIONS, console
from speaking import practice
from writing import WritingScreen, score_writing, writing_tasks

CONFIG = Path(__file__).parent / "config.json"
DEFAULTS = {"llm_url": "http://localhost:8080/v1", "model": "default"}


def quiet():
    """Send all warnings/errors (incl. C-library stderr) to debug.log, not the UI."""
    warnings.filterwarnings("ignore")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Textual 8.x draws the TUI to sys.__stderr__, so keep a copy of the real
    # terminal fd before redirecting fd 2 to the log
    sys.__stderr__ = os.fdopen(os.dup(2), "w")
    log = open(DEBUG_LOG, "a")
    os.dup2(log.fileno(), 2)
    sys.stderr = log


def history_rows():
    files = sorted(SESSIONS.glob("*.json")) if SESSIONS.exists() else []
    rows = []
    for f in files:
        s = json.loads(f.read_text())
        rep = (
            f"{s['repeat']['score']}/4  ({s['repeat']['avg_accuracy']:.0%} acc)"
            if "repeat" in s
            else "—"
        )
        iv = s.get("interview")
        ivs = (
            f"{iv['overall']}/4  (F{iv['fluency']} I{iv['intelligibility']} "
            f"L{iv['language_use']} O{iv['organization']})"
            if iv
            else "—"
        )
        w = s.get("writing") or {}
        parts = []
        if "build" in w:
            parts.append(f"B {w['build']['correct']}/{w['build']['total']}")
        if "email" in w:
            parts.append(f"E {w['email']['score']}/5")
        if "discussion" in w:
            parts.append(f"D {w['discussion']['score']}/5")
        ws = "  ".join(parts) or "—"
        rows.append((s["timestamp"], rep, ivs, ws))
    return rows


def history(args):
    rows = history_rows()
    if not rows:
        console.print("[dim]No sessions yet.[/dim]")
        return
    table = Table(title="Practice History")
    table.add_column("When")
    table.add_column("Listen and Repeat")
    table.add_column("Take an Interview")
    table.add_column("Writing")
    for row in rows:
        table.add_row(*row)
    console.print(table)


class HistoryScreen(Screen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def compose(self):
        yield Header()
        yield DataTable(cursor_type="row")
        yield Footer()

    def on_mount(self):
        table = self.query_one(DataTable)
        table.add_columns("When", "Listen and Repeat", "Take an Interview", "Writing")
        rows = history_rows()
        if rows:
            table.add_rows(rows)
        else:
            self.mount(Label("No sessions yet.", id="empty"))


class SettingsScreen(Screen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, args):
        super().__init__()
        self.args = args

    def compose(self):
        yield Header()
        yield Label("LLM endpoint URL", classes="cfg-label")
        yield Input(value=self.args.llm_url, id="llm-url")
        yield Label("Model", classes="cfg-label")
        yield Input(value=self.args.model, id="model")
        yield Label("Enter saves and goes back.", classes="cfg-label")
        yield Footer()

    def on_input_submitted(self, event):
        self.args.llm_url = (
            self.query_one("#llm-url", Input).value.strip() or DEFAULTS["llm_url"]
        )
        self.args.model = (
            self.query_one("#model", Input).value.strip() or DEFAULTS["model"]
        )
        CONFIG.write_text(
            json.dumps({"llm_url": self.args.llm_url, "model": self.args.model})
        )
        self.app.pop_screen()


class CoachApp(App):
    TITLE = "TOEFL Coach"
    CSS = """
    #topic { margin: 1 2 0 2; }
    ListView { margin: 1 2; background: transparent; }
    ListItem { padding: 0 1; }
    #empty { margin: 1 2; color: $text-muted; }
    .cfg-label { margin: 1 2 0 2; color: $text-muted; }
    SettingsScreen Input { margin: 0 2; }
    #task-prompt { margin: 1 2 0 2; height: auto; }
    #timer { margin: 1 2 0 2; color: $text-muted; }
    #answer { margin: 1 2; height: 1fr; }
    """
    BINDINGS = [Binding("q", "quit", "Quit")]

    def __init__(self, args):
        super().__init__()
        self.args = args

    def compose(self):
        yield Header()
        yield Input(placeholder="Topic (leave blank for random)", id="topic")
        yield ListView(
            ListItem(Label("Speaking test — full"), id="full"),
            ListItem(Label("Speaking test — Listen and Repeat"), id="repeat"),
            ListItem(Label("Speaking test — Take an Interview"), id="interview"),
            ListItem(Label("Writing test — full"), id="writing"),
            ListItem(Label("Writing test — Build a Sentence"), id="build"),
            ListItem(Label("Writing test — Write an Email"), id="email"),
            ListItem(Label("Writing test — Academic Discussion"), id="discussion"),
            ListItem(Label("Settings"), id="settings"),
            ListItem(Label("History"), id="history"),
        )
        yield Footer()

    def on_mount(self):
        self.query_one(ListView).focus()

    def on_list_view_selected(self, event: ListView.Selected):
        if event.item.id == "history":
            self.push_screen(HistoryScreen())
            return
        if event.item.id == "settings":
            self.push_screen(SettingsScreen(self.args))
            return
        self.args.task = event.item.id
        self.args.topic = self.query_one("#topic", Input).value.strip() or None
        if event.item.id in ("writing", "build", "email", "discussion"):
            kinds = (
                ("build", "email", "discussion")
                if event.item.id == "writing"
                else (event.item.id,)
            )
            # LLM calls run suspended so the clipboard fallback can read stdin;
            # the typing itself happens in WritingScreen
            tasks = self._run_suspended(writing_tasks, self.args, kinds)
            if tasks:
                self._writing_tasks = tasks
                self.push_screen(WritingScreen(tasks), self._finish_writing)
            return
        # ponytail: speaking flow is blocking audio I/O on the raw terminal,
        # so it runs suspended; port it to Textual widgets if async ever matters
        self._run_suspended(practice, self.args)

    def _finish_writing(self, answers):
        if answers is not None:
            self._run_suspended(score_writing, self.args, self._writing_tasks, answers)

    def _run_suspended(self, fn, *args):
        with self.suspend():
            console.clear()
            result = None
            try:
                result = fn(*args)
            except KeyboardInterrupt:
                console.print("\n[dim]Interrupted.[/dim]")
            except Exception:
                traceback.print_exc()  # stderr → debug.log
                console.print(
                    "[red]Something went wrong.[/red] "
                    f"[dim]Details in {DEBUG_LOG.name}.[/dim]"
                )
            # a returned value means we continue straight into a Textual screen
            if result is None:
                input("\nPress Enter to continue...")
            return result


def main():
    cfg = {**DEFAULTS, **(json.loads(CONFIG.read_text()) if CONFIG.exists() else {})}
    p = argparse.ArgumentParser(description="TOEFL Speaking Coach")
    p.add_argument("--llm-url", default=cfg["llm_url"])
    p.add_argument("--model", default=cfg["model"])
    p.add_argument(
        "--copy",
        action="store_true",
        help="copy prompts to clipboard for a third-party LLM",
    )
    sub = p.add_subparsers(dest="cmd")

    pr = sub.add_parser("practice", help="do a speaking practice (non-interactive)")
    pr.add_argument(
        "--task",
        choices=["full", "repeat", "interview"],
        default="full",
        help="full test or a single task type",
    )
    pr.add_argument("--topic", help="scenario topic, e.g. 'the campus library'")
    pr.set_defaults(func=practice)

    hi = sub.add_parser("history", help="list past scores")
    hi.set_defaults(func=history)

    args = p.parse_args()
    quiet()
    if args.cmd is None:
        CoachApp(args).run()
    else:
        args.func(args)


if __name__ == "__main__":
    main()
