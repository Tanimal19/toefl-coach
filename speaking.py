"""TOEFL speaking test: Listen and Repeat and Take an Interview."""
import random
import time
from datetime import datetime

from rich.panel import Panel
from rich.table import Table

import llm
from common import console, save_session

# ponytail: variety comes from random.choice here, not from the LLM —
# small models anchor on the few-shot example and repeat themselves
REPEAT_SETTINGS = [
    "a university library orientation",
    "a chemistry lab safety briefing",
    "a campus dining hall introduction",
    "a natural history museum guided tour",
    "a dormitory move-in day orientation",
    "a city bus tour for new students",
    "a hospital volunteer orientation",
    "a botanical garden tour",
    "an art studio open house",
    "a career center workshop",
    "a computer lab introduction",
    "a theater backstage tour",
    "a sports stadium tour",
    "a student radio station visit",
    "an airport arrival orientation for exchange students",
    "a campus bookstore staff training",
    "a recycling center tour",
    "a swimming pool facility introduction",
    "a music practice building tour",
    "a campus health center visit",
]

INTERVIEW_SITUATIONS = [
    "applying for a study-abroad scholarship",
    "a research study on social media habits",
    "a campus newspaper interview about student life",
    "a part-time job interview at a campus cafe",
    "a survey about environmental habits",
    "joining a community volunteer program",
    "a research study on sleep and study habits",
    "applying to be a dormitory resident assistant",
    "a podcast interview about hobbies and free time",
    "a study on technology use in education",
    "applying for a summer internship program",
    "a survey about public transportation",
    "a research interview about food and cooking habits",
    "an interview for joining a debate club",
    "a study about travel experiences",
    "an interview about part-time work experience",
    "a survey on fitness and exercise routines",
    "a research study on friendship and community",
    "an interview about your hometown and culture",
    "a study on career goals and planning",
]

REPEAT_PROMPT = """Create a TOEFL "Listen and Repeat" speaking task{topic}.
Stick to that setting. Write 8 sentences a guide would say, getting
progressively longer and more complex: start around 5 words, end around
18 words.

Reply with ONLY this JSON, no markdown fences. Example of the exact format —
copy the format only, the content must match YOUR assigned setting above:
{{"scenario": "A staff member gives a tour of the campus gym.",
"sentences": [
"Welcome to our campus gym.",
"Cardio machines are near the entrance.",
"Free weights are in the back.",
"You can borrow a lock from the front desk.",
"All of our locker rooms are equipped with showers and towels.",
"Our fitness instructors hold exercise classes over here.",
"You can check the schedule for available classes and timings.",
"If you have any questions, please seek assistance from the attendants at the help desk."
]}}"""

INTERVIEW_PROMPT = """Create a TOEFL "Take an Interview" speaking task{topic}.
Stick to that situation. Write 4 questions:
- Q1-Q2: factual information and personal experience
- Q3-Q4: express and support opinions on broader issues

Reply with ONLY this JSON, no markdown fences. Example of the exact format —
copy the format only, the content must match YOUR assigned situation above:
{{"intro": "Thank you for agreeing to participate. I'd like to ask you some questions about your experiences with lifelong learning.",
"questions": [
"First, do you currently engage in any activities aimed at obtaining new skills or knowledge? How often do you do this?",
"Can you describe one or two ways you like to study new things? For example, do you take online courses, read books, or attend workshops?",
"If money and time were not issues, what skill would you like to learn or what new knowledge would you like to develop? And why?",
"Some people believe that, as adults, continuing education and gaining new knowledge are essential for personal development. Do you agree or disagree with this viewpoint? Why?"
]}}"""

INTERVIEW_SCORE_PROMPT = """You are a TOEFL speaking rater for the "Take an
Interview" task. Score the whole interview on the official dimensions, 0-4 each:
- fluency: pace, pauses, hesitations
- intelligibility: judged here from transcript clarity plus the ASR-confidence
  proxy given below (higher confidence = clearer speech)
- language_use: vocabulary diversity/richness, grammatical accuracy
- organization: coherence, discourse connectives, answering the question

Interviewer intro: {intro}

{qa_block}

Speech metrics across all answers: {wpm} words/min average, {long_pauses}
pauses >1.5s, {hesitations} filler words (um/uh), type-token ratio {ttr},
ASR confidence {confidence} (0-1, pronunciation-clarity proxy).

Reply with ONLY this JSON, no markdown fences. Example of the exact format and
of the concrete, transcript-specific style expected in feedback:
{{"fluency": 3, "intelligibility": 3, "language_use": 2, "organization": 3,
"overall": 3,
"feedback": "1. In Q2 you repeated 'very good' four times; vary it with 'valuable', 'rewarding', or 'worthwhile'. 2. Your Q4 opinion lacked a reason; after 'I agree' add 'because...' with one concrete example. 3. You said 'peoples' twice; 'people' is already plural. 4. Good use of 'however' in Q3; also try 'on the other hand' or 'in contrast'. 5. Reduce fillers: 6 'um's in under 3 minutes; pause silently instead."}}"""


def repeat_prompt(topic: str | None) -> str:
    topic = topic or random.choice(REPEAT_SETTINGS)
    return REPEAT_PROMPT.format(topic=f" set in the context of {topic}")


def interview_prompt(topic: str | None) -> str:
    topic = topic or random.choice(INTERVIEW_SITUATIONS)
    return INTERVIEW_PROMPT.format(topic=f" about {topic}")


def run_repeat(args):
    import speech

    # LLM calls stay outside console.status: clipboard fallback needs stdin
    console.print("[dim]Generating Listen and Repeat task...[/dim]")
    task = llm.parse_json(
        llm.ask(repeat_prompt(args.topic), args.llm_url, args.model, args.copy)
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
            border_style="accent",
        )
    )
    time.sleep(2)

    n = len(task["sentences"])
    audios = []
    for i, sentence in enumerate(task["sentences"], 1):
        console.print(f"[accent]Sentence {i}/{n}[/accent] [dim]listen...[/dim]")
        speech.speak(sentence)  # text intentionally not shown
        speech.beep()
        # ponytail: recording window scaled to sentence length
        audios.append(speech.record(max(6, 0.5 * len(sentence.split()) + 3)))

    with console.status("Scoring Part 1..."):
        items, accs = [], []
        for sentence, audio in zip(task["sentences"], audios):
            r = speech.transcribe(audio)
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
        style = "good" if it["accuracy"] >= 0.75 else "warn" if it["accuracy"] >= 0.4 else "bad"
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


def run_interview(args):
    import speech

    console.print("[dim]Generating Take an Interview task...[/dim]")
    task = llm.parse_json(
        llm.ask(interview_prompt(args.topic), args.llm_url, args.model, args.copy)
    )
    with console.status("Loading speech models..."):
        speech._get_stt()
        speech._get_tts()

    console.print(
        Panel(
            "The interviewer will ask questions by voice.\n"
            "Answer after the beep.",
            title="🎤 Part 2 — Take an Interview",
            border_style="accent",
        )
    )
    speech.speak(task["intro"])
    console.print(f"[bold]Interviewer:[/bold] {task['intro']}\n")

    answers = []
    for i, question in enumerate(task["questions"], 1):
        console.print(f"[accent]Question {i}/4[/accent] [dim]listen...[/dim]")
        speech.speak(question)  # question text shown only after answering
        speech.beep()
        answer_sec = 30 if i <= 2 else 45  # factual Qs shorter, opinion Qs longer
        audio = speech.record(answer_sec)
        with console.status("Transcribing..."):
            r = speech.transcribe(audio)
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
            INTERVIEW_SCORE_PROMPT.format(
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
    console.print(Panel(score["feedback"], title="Feedback", border_style="good"))

    return {"intro": task["intro"], "answers": answers, **score}


def practice(args):
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    session = {"timestamp": ts, "task": args.task}

    if args.task in ("speaking", "repeat"):
        session["repeat"] = run_repeat(args)
    if args.task in ("speaking", "interview"):
        session["interview"] = run_interview(args)

    save_session(session)
