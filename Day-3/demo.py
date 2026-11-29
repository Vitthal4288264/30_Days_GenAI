"""Estimate tokens, context fit and cost. Usage: python demo.py [url] [specs.json]

With no URL it uses a built-in sample page, fully offline. The built-in prices are made-up
demo numbers, not real quotes: pass your own specs.json (see load_specs) for real models.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.llm.tokens import count_messages, estimate_call, format_estimate, load_specs, trim_history
from genai30.web.summarizer import FetchError, build_messages, fetch_html, html_to_page

DEMO_SPECS = """{
  "example-small": {"context_window": 2048, "input_per_mtok": 0.15, "output_per_mtok": 0.60},
  "example-large": {"context_window": 128000, "input_per_mtok": 2.50, "output_per_mtok": 10.00},
  "example-local": {"context_window": 8192}
}"""
SAMPLE = "<title>Rocket Weekly</title><h1>Launch notes</h1>" + "".join(
    f"<p>Paragraph {i}: the booster landed softly, the crew waved, and the telemetry looked fine.</p>"
    for i in range(1, 151)
)

url = sys.argv[1] if len(sys.argv) > 1 else None
specs = load_specs(Path(sys.argv[2]).read_text() if len(sys.argv) > 2 else DEMO_SPECS)

html = SAMPLE
if url:
    try:
        html = fetch_html(url)
    except FetchError as err:
        print(f"[offline fallback] {err}")
page = html_to_page(html, url or "")
print(f"page text: {len(page.text)} characters\n")

print("== summarising the page: prompt size, reply reserve 500 tokens ==")
for name, spec in specs.items():
    for max_chars in (1000, 6000, 20000):
        est = estimate_call(build_messages(page, max_chars), spec, max_output_tokens=500)
        print(format_estimate(est, f"{name:14} max_chars={max_chars:<6}"))

print("\n== a long chat trimmed to fit the smallest window ==")
chat = [{"role": "system", "content": "You are a concise assistant."}]
for turn in range(1, 81):
    chat.append({"role": "user", "content": f"Question {turn}: tell me something about rockets."})
    chat.append({"role": "assistant", "content": f"Answer {turn}: rockets burn fuel to push mass out the back."})
smallest = min(specs.values(), key=lambda s: s.context_window)
budget = smallest.context_window - 500  # leave room for a 500-token reply
trimmed = trim_history(chat, budget)
print(f"{len(chat)} messages, {count_messages(chat)} tokens -> {len(trimmed)} messages, {count_messages(trimmed)} tokens")
print(f"system prompt kept; oldest message kept: {trimmed[1]['content'][:40]!r}")
