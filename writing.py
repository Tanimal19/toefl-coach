"""TOEFL writing test: prompts, task generation, scoring, and the Textual screen."""

import random
import re
import time
from datetime import datetime

from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Footer, Header, Label, Static, TextArea

import llm
from common import console, save_session
from speaking import REPEAT_SETTINGS

TIME_LIMITS = {"build": 90, "email": 7 * 60, "discussion": 10 * 60}

EMAIL_SCENARIOS = [
    "a schedule conflict with a club activity you signed up for",
    "a noisy neighbor in your dormitory",
    "borrowing equipment from a university department",
    "a lost item you left in a campus building",
    "requesting an extension on a course assignment",
    "organizing a study group for a difficult class",
    "a problem with a food order for a student event",
    "volunteering to help at a campus open day",
    "a billing mistake on your student account",
    "inviting a professor to speak at a student club",
]

DISCUSSION_TOPICS = [
    "whether universities should require attendance",
    "working while studying",
    "the impact of social media on learning",
    "online classes versus in-person classes",
    "whether grades motivate students to learn",
    "living on campus versus off campus",
    "group projects versus individual work",
    "whether cities should invest more in public transportation",
    "the value of studying art and music",
    "whether technology makes people more or less productive",
]

BUILD_PROMPT = """Create 5 sentences for a TOEFL "Build a Sentence" writing
task on the topic: {topic}. Each must be one grammatical sentence of
7 to 12 words with a single natural word order. Avoid sentences whose words
could be rearranged into a different correct sentence. Avoid numbers and proper nouns in the sentences.

Reply with ONLY this JSON, no markdown fences. Example of the exact format —
copy the format only, the content must match YOUR assigned setting above:
{{"sentences": [
"The gym offers free classes every weekday morning.",
"Members must return equipment to the front desk after use.",
"Our new swimming pool will open at the end of March.",
"Please bring your student card when you visit the gym.",
"Lockers on the second floor are reserved for staff members."
]}}"""

EMAIL_PROMPT = """Create a TOEFL "Write an Email" task on the topic: {topic}.
Describe a concrete situation the test taker is in, name a recipient, and
give three things the email must do.

Reply with ONLY this JSON, no markdown fences. Example of the exact format —
copy the format only, the content must match YOUR assigned topic above:
{{"scenario": "You recently joined the university hiking club. The club's first trip is this Saturday, but you just learned you have a mandatory lab session that day.",
"to": "the club organizer, Ms. Rivera",
"points": [
"explain why you cannot join the trip",
"ask how you can find out about future trips",
"suggest one way you could still help with this trip"
]}}"""

DISCUSSION_PROMPT = """Create a TOEFL "Write for an Academic Discussion" task
on the topic: {topic}. A professor poses an opinion question, then two students give
short posts taking different positions (2-3 sentences each).

Reply with ONLY this JSON, no markdown fences. Example of the exact format —
copy the format only, the content must match YOUR assigned topic above:
{{"professor": "This week we discussed how companies attract customers. Some people think advertising tells us useful things about products; others think it mostly manipulates us. What do you think, and why?",
"students": [
{{"name": "Maria", "post": "I think advertising is useful. Without ads I would never hear about new products, and comparing ads helps me choose."}},
{{"name": "Daniel", "post": "I disagree. Ads are designed to create desires we didn't have. They show a lifestyle, not real information about the product."}}
]}}"""

EMAIL_SCORE_PROMPT = """You are a TOEFL writing rater for the "Write an Email"
task. Score the response 0-5 against the official criteria: achieves the
communication goal and covers all required points; adequately elaborated,
clear, and cohesive; accurate and varied grammar and vocabulary; correct
spelling, punctuation, and capitalization.

Task — write an email to {to}.
Scenario: {scenario}
The email must: {points}

Response ({words} words):
{response}

Reply with ONLY this JSON, no markdown fences. Example of the exact format and
of the concrete, response-specific style expected in feedback:
{{"score": 3,
"feedback": "1. You covered the conflict and the question about future trips, but never suggested a way to help — the third required point is missing. 2. 'I am very sorry because I cannot come' — drop 'because'; 'sorry that I cannot come'. 3. Good closing formula. 4. Vary 'I want': try 'I would like' or 'I was hoping to'."}}"""

DISCUSSION_SCORE_PROMPT = """You are a TOEFL writing rater for the "Write for
an Academic Discussion" task. Score the response 0-5 against the official
criteria: a relevant, clearly elaborated position that engages the discussion;
adequately supported with reasons or examples; accurate and varied grammar and
vocabulary; correct spelling, punctuation, and capitalization.

Professor's post: {professor}

Other students:
{posts}

Response ({words} words):
{response}

Reply with ONLY this JSON, no markdown fences. Example of the exact format and
of the concrete, response-specific style expected in feedback:
{{"score": 3,
"feedback": "1. You stated a clear position and referenced Maria's point — good discussion engagement. 2. Your only support is 'it is good for students'; add one concrete example, e.g. a class where this happened to you. 3. 'peoples opinions' → 'people's opinions'. 4. Nice use of 'on the other hand' to contrast."}}"""


def build_prompt(topic: str | None) -> str:
    topic = topic or random.choice(REPEAT_SETTINGS)
    return BUILD_PROMPT.format(topic=topic)


def email_prompt(topic: str | None) -> str:
    topic = topic or random.choice(EMAIL_SCENARIOS)
    return EMAIL_PROMPT.format(topic=topic)


def discussion_prompt(topic: str | None) -> str:
    topic = topic or random.choice(DISCUSSION_TOPICS)
    return DISCUSSION_PROMPT.format(topic=topic)


def writing_tasks(args, kinds=("build", "email", "discussion")):
    """Generate the requested writing task types; returns [(kind, payload), ...]."""
    console.print("[dim]Generating writing test...[/dim]")
    tasks = []
    if "build" in kinds:
        build = llm.parse_json(
            llm.ask(build_prompt(args.topic), args.llm_url, args.model, args.copy)
        )
        tasks += [("build", s) for s in build["sentences"]]
    if "email" in kinds:
        email = llm.parse_json(
            llm.ask(email_prompt(args.topic), args.llm_url, args.model, args.copy)
        )
        tasks.append(("email", email))
    if "discussion" in kinds:
        disc = llm.parse_json(
            llm.ask(discussion_prompt(args.topic), args.llm_url, args.model, args.copy)
        )
        tasks.append(("discussion", disc))
    return tasks


def _normalize(s):
    return " ".join(re.findall(r"[a-z']+", s.lower()))


def score_writing(args, tasks, answers):
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")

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
    writing = {}
    if build_items:
        correct = sum(it["correct"] for it in build_items)
        table = Table(title=f"Build a Sentence — {correct}/{len(build_items)}")
        table.add_column("#", justify="right")
        table.add_column("", justify="center")
        table.add_column("Target / You wrote")
        for i, it in enumerate(build_items, 1):
            mark = "[good]✓[/good]" if it["correct"] else "[bad]✗[/bad]"
            table.add_row(
                str(i),
                mark,
                f"{it['sentence']}\n[dim]{it['answer'] or '(nothing)'}[/dim]",
            )
        console.print(table)
        writing["build"] = {
            "items": build_items,
            "correct": correct,
            "total": len(build_items),
        }
    for (kind, payload), answer in zip(tasks, answers):
        if kind == "build":
            continue
        console.print(f"[dim]Scoring {kind}...[/dim]")
        words = len(answer.split())
        if kind == "email":
            prompt = EMAIL_SCORE_PROMPT.format(
                to=payload["to"],
                scenario=payload["scenario"],
                points="; ".join(payload["points"]),
                words=words,
                response=answer or "(no response)",
            )
            title = "Write an Email"
        else:
            prompt = DISCUSSION_SCORE_PROMPT.format(
                professor=payload["professor"],
                posts="\n".join(
                    f"{s['name']}: {s['post']}" for s in payload["students"]
                ),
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
                border_style="good",
            )
        )
        writing[kind] = {"response": answer, "words": words, **score}

    save_session({"timestamp": ts, "task": "writing", "writing": writing})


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
        area = TextArea(id="answer")
        area.border_title = "Your answer"
        yield area
        yield Footer()

    def on_mount(self):
        self.sub_title = "Writing test"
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
                f"  [$primary]{escape('  /  '.join(shuffled))}[/$primary]"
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
