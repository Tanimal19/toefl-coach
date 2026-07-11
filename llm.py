"""OpenAI-compatible LLM client, copy-paste fallback, and prompts."""
import json
import random
import subprocess
import sys
import urllib.error
import urllib.request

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


def repeat_prompt(topic: str | None) -> str:
    topic = topic or random.choice(REPEAT_SETTINGS)
    return REPEAT_PROMPT.format(topic=f" set in the context of {topic}")


def interview_prompt(topic: str | None) -> str:
    topic = topic or random.choice(INTERVIEW_SITUATIONS)
    return INTERVIEW_PROMPT.format(topic=f" about {topic}")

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


def ask(prompt: str, llm_url: str, model: str, copy_mode: bool,
        temperature: float = 0.9) -> str:
    if copy_mode:
        return _ask_clipboard(prompt)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }).encode()
    req = urllib.request.Request(
        f"{llm_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.load(resp)
        return data["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, OSError) as e:
        print(f"LLM endpoint unreachable: {e}", file=sys.stderr)
        print("Local LLM not available — switching to clipboard mode.")
        return _ask_clipboard(prompt)


def _ask_clipboard(prompt: str) -> str:
    subprocess.run("pbcopy", input=prompt.encode(), check=True)
    print("\n📋 Prompt copied to clipboard. Paste it into ChatGPT/Claude,")
    print("then paste the reply here and finish with an empty line:\n")
    lines = []
    for line in sys.stdin:
        if line.strip() == "" and lines:
            break
        lines.append(line)
    return "".join(lines).strip()


def parse_json(raw: str) -> dict:
    # ponytail: strip markdown fences / reasoning chatter, grab first {...} block
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON found in LLM reply:\n{raw}")
    return json.loads(raw[start : end + 1])
