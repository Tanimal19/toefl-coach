"""Helpers to call an OpenAI-compatible LLM, with a copy-paste fallback."""
import json
import subprocess
import sys
import urllib.error
import urllib.request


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
