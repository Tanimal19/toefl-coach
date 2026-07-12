"""TOEFL writing test: task generation, scoring, and the Textual screen."""

import json
import random
import re
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Footer, Header, Label, Static, TextArea

import llm

SESSIONS = Path(__file__).parent / "sessions"

console = Console(highlight=False)

TIME_LIMITS = {"build": 90, "email": 7 * 60, "discussion": 10 * 60}


def writing_tasks(args):
    """Generate the three writing task types; returns [(kind, payload), ...]."""
    console.print("[dim]Generating writing test...[/dim]")
    build = llm.parse_json(
        llm.ask(llm.build_prompt(args.topic), args.llm_url, args.model, args.copy)
    )
    email = llm.parse_json(
        llm.ask(llm.email_prompt(args.topic), args.llm_url, args.model, args.copy)
    )
    disc = llm.parse_json(
        llm.ask(llm.discussion_prompt(args.topic), args.llm_url, args.model, args.copy)
    )
    tasks = [("build", s) for s in build["sentences"]]
    tasks += [("email", email), ("discussion", disc)]
    return tasks


def _normalize(s):
    return " ".join(re.findall(r"[a-z']+", s.lower()))


def score_writing(args, tasks, answers):
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    SESSIONS.mkdir(exist_ok=True)

    build_items = []
    for (kind, payload), answer in zip(tasks, answers):
        if kind == "build":
            build_items.append(
                {
                    "sentence": payload,
                    "answer": answer,
                    "correct": _normalize(answer) == _normalize(payload),
                }
            )
    correct = sum(it["correct"] for it in build_items)
    table = Table(title=f"Build a Sentence — {correct}/{len(build_items)}")
    table.add_column("#", justify="right")
    table.add_column("", justify="center")
    table.add_column("Target / You wrote")
    for i, it in enumerate(build_items, 1):
        mark = "[green]✓[/green]" if it["correct"] else "[red]✗[/red]"
        table.add_row(
            str(i), mark, f"{it['sentence']}\n[dim]{it['answer'] or '(nothing)'}[/dim]"
        )
    console.print(table)

    writing = {
        "build": {"items": build_items, "correct": correct, "total": len(build_items)}
    }
    for (kind, payload), answer in zip(tasks, answers):
        if kind == "build":
            continue
        console.print(f"[dim]Scoring {kind}...[/dim]")
        words = len(answer.split())
        if kind == "email":
            prompt = llm.EMAIL_SCORE_PROMPT.format(
                to=payload["to"],
                scenario=payload["scenario"],
                points="; ".join(payload["points"]),
                words=words,
                response=answer or "(no response)",
            )
            title = "Write an Email"
        else:
            prompt = llm.DISCUSSION_SCORE_PROMPT.format(
                professor=payload["professor"],
                posts="\n".join(f"{s['name']}: {s['post']}" for s in payload["students"]),
                words=words,
                response=answer or "(no response)",
            )
            title = "Write for an Academic Discussion"
        score = llm.parse_json(
            llm.ask(prompt, args.llm_url, args.model, args.copy, temperature=0.2)
        )
        console.print(
            Panel(
                score["feedback"],
                title=f"{title} — {score['score']}/5  ({words} words)",
                border_style="green",
            )
        )
        writing[kind] = {"response": answer, "words": words, **score}

    (SESSIONS / f"{ts}.json").write_text(
        json.dumps(
            {"timestamp": ts, "task": "writing", "writing": writing},
            indent=2,
            ensure_ascii=False,
        )
    )
    console.print(f"\n[dim]💾 Saved to sessions/{ts}.json[/dim]")


class WritingScreen(Screen):
    """Walks through writing tasks one by one; dismisses with the answers."""

    BINDINGS = [
        Binding("ctrl+s", "submit", "Submit answer"),
        Binding("escape", "abort", "Abort test"),
    ]

    def __init__(self, tasks):
        super().__init__()
        self.tasks = tasks
        self.answers = []
        self.idx = 0
        self.deadline = 0.0

    def compose(self):
        yield Header()
        yield Static(id="task-prompt")
        yield Label(id="timer")
        yield TextArea(id="answer")
        yield Footer()

    def on_mount(self):
        self.set_interval(1, self._tick)
        self._show_task()

    def _show_task(self):
        kind, payload = self.tasks[self.idx]
        n = len(self.tasks)
        if kind == "build":
            words = payload.split()
            shuffled = words[:]
            while shuffled == words:
                random.shuffle(shuffled)
            body = (
                f"[bold]Build a Sentence[/bold]  [dim]task {self.idx + 1}/{n}[/dim]\n\n"
                "Arrange all of these words into one correct sentence and type it:\n\n"
                f"  [cyan]{escape('  /  '.join(shuffled))}[/cyan]"
            )
        elif kind == "email":
            points = "\n".join(f"  • {escape(p)}" for p in payload["points"])
            body = (
                f"[bold]Write an Email[/bold]  [dim]task {self.idx + 1}/{n}[/dim]\n\n"
                f"{escape(payload['scenario'])}\n\n"
                f"Write an email to {escape(payload['to'])}. In your email:\n{points}\n\n"
                "[dim]Aim for 80+ words.[/dim]"
            )
        else:
            posts = "\n\n".join(
                f"[bold]{escape(s['name'])}:[/bold] {escape(s['post'])}"
                for s in payload["students"]
            )
            body = (
                f"[bold]Write for an Academic Discussion[/bold]  [dim]task {self.idx + 1}/{n}[/dim]\n\n"
                f"[bold]Professor:[/bold] {escape(payload['professor'])}\n\n{posts}\n\n"
                "[dim]Write your own post. Aim for 100+ words.[/dim]"
            )
        self.query_one("#task-prompt", Static).update(body)
        area = self.query_one(TextArea)
        area.text = ""
        area.focus()
        self.deadline = time.monotonic() + TIME_LIMITS[kind]
        self._tick()

    def _tick(self):
        left = int(self.deadline - time.monotonic())
        if left <= 0:
            self.action_submit()
        else:
            self.query_one("#timer", Label).update(f"⏱ {left // 60}:{left % 60:02d}")

    def action_submit(self):
        self.answers.append(self.query_one(TextArea).text.strip())
        self.idx += 1
        if self.idx == len(self.tasks):
            self.dismiss(self.answers)
        else:
            self._show_task()

    def action_abort(self):
        self.dismiss(None)
