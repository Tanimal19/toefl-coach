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


def repeat_prompt(topic: str | None) -> str:
    topic = topic or random.choice(REPEAT_SETTINGS)
    return REPEAT_PROMPT.format(topic=f" set in the context of {topic}")


def interview_prompt(topic: str | None) -> str:
    topic = topic or random.choice(INTERVIEW_SITUATIONS)
    return INTERVIEW_PROMPT.format(topic=f" about {topic}")


def build_prompt(topic: str | None) -> str:
    topic = topic or random.choice(REPEAT_SETTINGS)
    return BUILD_PROMPT.format(topic=topic)


def email_prompt(topic: str | None) -> str:
    topic = topic or random.choice(EMAIL_SCENARIOS)
    return EMAIL_PROMPT.format(topic=topic)


def discussion_prompt(topic: str | None) -> str:
    topic = topic or random.choice(DISCUSSION_TOPICS)
    return DISCUSSION_PROMPT.format(topic=topic)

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


BUILD_PROMPT = """Create 5 sentences for a TOEFL "Build a Sentence" writing
task, set in the context of {topic}. Each must be one grammatical sentence of
7 to 12 words with a single natural word order (avoid sentences whose words
could be rearranged into a different correct sentence).

Reply with ONLY this JSON, no markdown fences. Example of the exact format —
copy the format only, the content must match YOUR assigned setting above:
{{"sentences": [
"The gym offers free classes every weekday morning.",
"Members must return equipment to the front desk after use.",
"Our new swimming pool will open at the end of March.",
"Please bring your student card when you visit the gym.",
"Lockers on the second floor are reserved for staff members."
]}}"""

EMAIL_PROMPT = """Create a TOEFL "Write an Email" task about {topic}.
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
about {topic}. A professor poses an opinion question, then two students give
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
    print(f"\n──── prompt ────\n{prompt}\n────────────────")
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
