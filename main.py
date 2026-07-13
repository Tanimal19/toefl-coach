"""TOEFL Coach: speaking and writing practice. Run with `uv run main.py`."""

import json
import os
import sys
import traceback
import warnings
from types import SimpleNamespace

from textual.app import App
from textual.binding import Binding
from textual.screen import ModalScreen, Screen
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
DEFAULTS = {"llm_url": "http://localhost:8080/v1", "model": "default", "copy": False}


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


class HistoryScreen(Screen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def compose(self):
        yield Header()
        yield DataTable(cursor_type="row")
        yield Footer()

    def on_mount(self):
        self.sub_title = "History"
        table = self.query_one(DataTable)
        table.border_title = "Past sessions"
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
        url = Input(value=self.args.llm_url, id="llm-url")
        url.border_title = "LLM endpoint URL"
        yield url
        model = Input(value=self.args.model, id="model")
        model.border_title = "Model"
        yield model
        yield Label("Enter saves and goes back.", classes="cfg-hint")
        yield Footer()

    def on_mount(self):
        self.sub_title = "Settings"

    def on_input_submitted(self, event):
        self.args.llm_url = (
            self.query_one("#llm-url", Input).value.strip() or DEFAULTS["llm_url"]
        )
        self.args.model = (
            self.query_one("#model", Input).value.strip() or DEFAULTS["model"]
        )
        CONFIG.write_text(
            json.dumps(
                {
                    "llm_url": self.args.llm_url,
                    "model": self.args.model,
                    "copy": self.args.copy,
                }
            )
        )
        self.app.pop_screen()


class TopicScreen(ModalScreen):
    """Asks for a topic before a test starts; dismisses with '' for random,
    None on cancel."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self):
        topic = Input(placeholder="leave blank for random, Enter to start")
        topic.border_title = "Topic"
        yield topic

    def on_input_submitted(self, event):
        self.dismiss(event.value.strip())

    def action_cancel(self):
        self.dismiss(None)


class CoachApp(App):
    TITLE = "TOEFL Coach"
    SUB_TITLE = "speaking & writing practice"
    CSS = """
    Input, TextArea, ListView, DataTable {
        border: round $primary 50%;
        border-title-color: $primary;
    }
    Input:focus, TextArea:focus, ListView:focus, DataTable:focus {
        border: round $primary;
    }
    TopicScreen { align: center middle; }
    TopicScreen Input { width: 60; }
    ListView { margin: 1 2; padding: 0 1; background: transparent; }
    ListItem { padding: 0 1; }
    #empty { margin: 1 2; color: $text-muted; }
    DataTable { margin: 1 2; }
    SettingsScreen Input { margin: 1 2 0 2; }
    .cfg-hint { margin: 1 2 0 2; color: $text-muted; }
    #task-prompt {
        margin: 1 2 0 2; padding: 1 2; height: auto;
        background: $surface; border: round $surface;
    }
    #timer { margin: 1 2 0 2; color: $warning; text-style: bold; }
    #answer { margin: 1 2; height: 1fr; }
    """
    BINDINGS = [Binding("q", "quit", "Quit")]

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.theme = "catppuccin-mocha"

    def compose(self):
        yield Header()
        menu = ListView(
            ListItem(Label("Speaking test"), id="speaking"),
            ListItem(Label("Speaking test — Listen and Repeat"), id="repeat"),
            ListItem(Label("Speaking test — Take an Interview"), id="interview"),
            ListItem(Label("Writing test"), id="writing"),
            ListItem(Label("Writing test — Build a Sentence"), id="build"),
            ListItem(Label("Writing test — Write an Email"), id="email"),
            ListItem(Label("Writing test — Academic Discussion"), id="discussion"),
            ListItem(Label("Settings"), id="settings"),
            ListItem(Label("History"), id="history"),
        )
        menu.border_title = "Practice"
        yield menu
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
        task = event.item.id
        self.push_screen(TopicScreen(), lambda topic: self._start(task, topic))

    def _start(self, task, topic):
        if topic is None:  # cancelled
            return
        self.args.task = task
        self.args.topic = topic or None
        if task in ("writing", "build", "email", "discussion"):
            kinds = ("build", "email", "discussion") if task == "writing" else (task,)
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
                    "[bad]Something went wrong.[/bad] "
                    f"[dim]Details in {DEBUG_LOG.name}.[/dim]"
                )
            # a returned value means we continue straight into a Textual screen
            if result is None:
                input("\nPress Enter to continue...")
            return result


def main():
    cfg = {**DEFAULTS, **(json.loads(CONFIG.read_text()) if CONFIG.exists() else {})}
    quiet()
    CoachApp(SimpleNamespace(**cfg)).run()


if __name__ == "__main__":
    main()
