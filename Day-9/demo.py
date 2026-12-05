"""Hugging Face pipelines CLI. Usage: python demo.py [--real]

No arguments: offline. Three hand-written fake runners stand in for the models, so only the command line,
the result handling and the output formats are real. The fake answers come from simple word rules.
--real: run the same commands on real models (needs `pip install -e .[hf]`; the first run downloads them).
Sentiment and NER use HF_SENTIMENT_MODEL / HF_NER_MODEL if set, else the transformers defaults. Question
answering runs only when HF_QA_MODEL names an extractive QA model.
"""

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.hf import load, main

STORY = "Ada Lovelace met Charles Babbage in London and wrote about his Analytical Engine."
KNOWN = {"Ada Lovelace": "PER", "Charles Babbage": "PER", "London": "LOC", "Analytical Engine": "MISC"}
COMMANDS = [
    ["sentiment", "I love how small this library call is.", "The download was painfully slow."],
    ["ner", STORY],
    ["qa", "Where did they meet?", "--context", STORY],
]


def fake_sentiment(texts, **options):
    return [{"label": "POSITIVE" if "love" in t else "NEGATIVE", "score": 0.99} for t in texts]


def fake_ner(text):
    found = []
    for name, label in KNOWN.items():
        for match in re.finditer(name, text):
            found.append({"entity_group": label, "word": name, "score": 0.98, "start": match.start(), "end": match.end()})
    return found


def fake_qa(question, context):
    match = re.search(r"\bin (\w+)", context)
    if not match:
        return {"answer": "", "score": 0.0, "start": 0, "end": 0}
    return {"answer": match.group(1), "score": 0.9, "start": match.start(1), "end": match.end(1)}


def fake_load(task, model):
    return {"sentiment": fake_sentiment, "ner": fake_ner, "qa": fake_qa}[task]


def run(argv):
    if argv not in ([], ["--real"]):
        print(__doc__, file=sys.stderr)
        return 2
    real, status = bool(argv), 0
    print("real models\n" if real else "offline: the models are fake\n")
    for command in COMMANDS:
        if real and command[0] == "qa" and not os.environ.get("HF_QA_MODEL"):
            print("(qa skipped: set HF_QA_MODEL to an extractive QA model)")
            continue
        print("$ python -m genai30.hf " + " ".join(f'"{a}"' if " " in a else a for a in command))
        status |= main(command, loader=load if real else fake_load)
        print()
    return status


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
