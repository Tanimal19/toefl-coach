"""TOEFL Speaking Coach. `uv run main.py` for the interactive TUI,
or `practice`/`history` subcommands for scripted use."""

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import llm

SESSIONS = Path(__file__).parent / "sessions"
DEBUG_LOG = Path(__file__).parent / "debug.log"

console = Console(highlight=False)


def quiet():
    """Send all warnings/errors (incl. C-library stderr) to debug.log, not the UI."""
    warnings.filterwarnings("ignore")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    log = open(DEBUG_LOG, "a")
    os.dup2(log.fileno(), 2)
    sys.stderr = log


def run_repeat(args, ts):
    import speech

    # LLM calls stay outside console.status: clipboard fallback needs stdin
    console.print("[dim]Generating Listen and Repeat task...[/dim]")
    task = llm.parse_json(
        llm.ask(llm.repeat_prompt(args.topic), args.llm_url, args.model, args.copy)
    )
    with console.status("Loading speech models..."):
        speech._get_stt()  # preload so transcription later doesn't stall the flow
        speech._get_tts()

    console.print(
        Panel(
            f"[bold]{task['scenario']}[/bold]\n\n"
            "You will hear sentences one by one.\n"
            "After the beep, repeat exactly what you heard.",
            title="🎧 Part 1 — Listen and Repeat",
            border_style="cyan",
        )
    )
    time.sleep(2)

    n = len(task["sentences"])
    wavs = []
    for i, sentence in enumerate(task["sentences"], 1):
        console.print(f"[cyan]Sentence {i}/{n}[/cyan] [dim]listen...[/dim]")
        speech.speak(sentence)  # text intentionally not shown
        speech.beep()
        wav = str(SESSIONS / f"{ts}-repeat{i}.wav")
        # ponytail: recording window scaled to sentence length
        speech.record(max(6, 0.5 * len(sentence.split()) + 3), wav)
        wavs.append(wav)

    with console.status("Scoring Part 1..."):
        items, accs = [], []
        for sentence, wav in zip(task["sentences"], wavs):
            r = speech.transcribe(wav)
            acc = speech.repeat_accuracy(sentence, r["text"])
            accs.append(acc)
            items.append({"sentence": sentence, **r, "accuracy": round(acc, 2)})

    avg = sum(accs) / len(accs)
    # ponytail: naive accuracy->band mapping, calibrate against real scores if it matters
    score = (
        4
        if avg >= 0.9
        else 3 if avg >= 0.75 else 2 if avg >= 0.55 else 1 if avg >= 0.3 else 0
    )

    table = Table(title=f"Listen and Repeat — {score}/4 (avg accuracy {avg:.0%})")
    table.add_column("#", justify="right")
    table.add_column("Acc", justify="right")
    table.add_column("Target / You said")
    for i, it in enumerate(items, 1):
        style = "green" if it["accuracy"] >= 0.75 else "yellow" if it["accuracy"] >= 0.4 else "red"
        table.add_row(
            str(i),
            f"[{style}]{it['accuracy']:.0%}[/{style}]",
            f"{it['sentence']}\n[dim]{it['text'] or '(nothing)'}[/dim]",
        )
    console.print(table)
    conf = sum(it["confidence"] for it in items) / len(items)
    console.print(f"[dim]Clarity proxy (ASR confidence): {conf:.2f}[/dim]")

    return {
        "scenario": task["scenario"],
        "items": items,
        "avg_accuracy": round(avg, 2),
        "score": score,
    }


def run_interview(args, ts):
    import speech

    console.print("[dim]Generating Take an Interview task...[/dim]")
    task = llm.parse_json(
        llm.ask(llm.interview_prompt(args.topic), args.llm_url, args.model, args.copy)
    )
    with console.status("Loading speech models..."):
        speech._get_stt()
        speech._get_tts()

    console.print(
        Panel(
            "The interviewer will ask questions by voice.\n"
            "Answer after the beep.",
            title="🎤 Part 2 — Take an Interview",
            border_style="magenta",
        )
    )
    speech.speak(task["intro"])
    console.print(f"[bold]Interviewer:[/bold] {task['intro']}\n")

    answers = []
    for i, question in enumerate(task["questions"], 1):
        console.print(f"[magenta]Question {i}/4[/magenta] [dim]listen...[/dim]")
        speech.speak(question)  # question text shown only after answering
        speech.beep()
        wav = str(SESSIONS / f"{ts}-interview{i}.wav")
        answer_sec = 30 if i <= 2 else 45  # factual Qs shorter, opinion Qs longer
        speech.record(answer_sec, wav)
        with console.status("Transcribing..."):
            r = speech.transcribe(wav)
        console.print(f"  [bold]Q:[/bold] {question}")
        console.print(f"  [bold]A:[/bold] [dim]{r['text'] or '(nothing detected)'}[/dim]\n")
        answers.append({"question": question, **r})

    console.print("[dim]Scoring Part 2...[/dim]")
    spoken = [a for a in answers if a["duration"] > 0] or answers
    qa_block = "\n\n".join(
        f"Q{i}: {a['question']}\nAnswer transcript: {a['text'] or '(no answer)'}"
        for i, a in enumerate(answers, 1)
    )
    score = llm.parse_json(
        llm.ask(
            llm.INTERVIEW_SCORE_PROMPT.format(
                intro=task["intro"],
                qa_block=qa_block,
                wpm=round(sum(a["wpm"] for a in spoken) / len(spoken)),
                long_pauses=sum(a["long_pauses"] for a in answers),
                hesitations=sum(a["hesitations"] for a in answers),
                ttr=speech.type_token_ratio([a["text"] for a in answers]),
                confidence=round(sum(a["confidence"] for a in spoken) / len(spoken), 2),
            ),
            args.llm_url,
            args.model,
            args.copy,
            temperature=0.2,  # scoring should be consistent, not creative
        )
    )

    table = Table(title=f"Take an Interview — overall {score['overall']}/4")
    table.add_column("Dimension")
    table.add_column("Score", justify="center")
    for dim in ("fluency", "intelligibility", "language_use", "organization"):
        table.add_row(dim.replace("_", " "), f"{score[dim]}/4")
    console.print(table)
    console.print(Panel(score["feedback"], title="Feedback", border_style="green"))

    return {"intro": task["intro"], "answers": answers, **score}


def practice(args):
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    SESSIONS.mkdir(exist_ok=True)
    session = {"timestamp": ts, "task": args.task}

    if args.task in ("full", "repeat"):
        session["repeat"] = run_repeat(args, ts)
    if args.task in ("full", "interview"):
        session["interview"] = run_interview(args, ts)

    (SESSIONS / f"{ts}.json").write_text(
        json.dumps(session, indent=2, ensure_ascii=False)
    )
    console.print(f"\n[dim]💾 Saved to sessions/{ts}.json[/dim]")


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
        rows.append((s["timestamp"], rep, ivs))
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
    for row in rows:
        table.add_row(*row)
    console.print(table)


from textual.app import App
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Input, Label, ListItem, ListView


class HistoryScreen(Screen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def compose(self):
        yield Header()
        yield DataTable(cursor_type="row")
        yield Footer()

    def on_mount(self):
        table = self.query_one(DataTable)
        table.add_columns("When", "Listen and Repeat", "Take an Interview")
        rows = history_rows()
        if rows:
            table.add_rows(rows)
        else:
            self.mount(Label("No sessions yet.", id="empty"))


class CoachApp(App):
    TITLE = "TOEFL Coach"
    CSS = """
    #topic { margin: 1 2 0 2; }
    ListView { margin: 1 2; background: transparent; }
    ListItem { padding: 0 1; }
    #empty { margin: 1 2; color: $text-muted; }
    """
    BINDINGS = [Binding("q", "quit", "Quit")]

    def __init__(self, args):
        super().__init__()
        self.args = args

    def compose(self):
        yield Header()
        yield Input(placeholder="Topic (leave blank for random)", id="topic")
        yield ListView(
            ListItem(Label("Full speaking test  (Listen and Repeat + Interview)"), id="full"),
            ListItem(Label("Listen and Repeat only"), id="repeat"),
            ListItem(Label("Take an Interview only"), id="interview"),
            ListItem(Label("History"), id="history"),
        )
        yield Footer()

    def on_mount(self):
        self.query_one(ListView).focus()

    def on_list_view_selected(self, event: ListView.Selected):
        if event.item.id == "history":
            self.push_screen(HistoryScreen())
            return
        self.args.task = event.item.id
        self.args.topic = self.query_one("#topic", Input).value.strip() or None
        # ponytail: speaking flow is blocking audio I/O on the raw terminal,
        # so it runs suspended; port it to Textual widgets if async ever matters
        with self.suspend():
            console.clear()
            try:
                practice(self.args)
            except KeyboardInterrupt:
                console.print("\n[dim]Practice interrupted.[/dim]")
            except Exception:
                traceback.print_exc()  # stderr → debug.log
                console.print(
                    "[red]Something went wrong.[/red] "
                    f"[dim]Details in {DEBUG_LOG.name}.[/dim]"
                )
            input("\nPress Enter to return to the menu...")


def main():
    p = argparse.ArgumentParser(description="TOEFL Speaking Coach")
    p.add_argument("--llm-url", default="http://localhost:8080/v1")
    p.add_argument("--model", default="default")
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
