"""Offline demo: prepare a fine-tuning file, break it on purpose, then follow a pretend fine-tuning job.

The products are made up (see ``genai30.pricing.sample``) and the job is scripted, so nothing is downloaded,
uploaded or paid for.
Run: python Day-23/demo.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.curation import split, write_jsonl  # noqa: E402
from genai30.finetune import build_examples, format_state, validate_file, wait  # noqa: E402
from genai30.pricing import synthetic_items  # noqa: E402

SYSTEM = "You estimate the price of a product in dollars. Reply in the form: Price is $12.34"


class PretendProvider:
    """Answers each poll with the next scripted job object. Time only moves when we 'sleep'."""

    def __init__(self, job_id):
        steps = ["validating_files", "queued", "queued", "queued", "running", "running", "running"]
        self.replies = [{"id": job_id, "status": status, "model": "base-model"} for status in steps]
        self.replies.append({"id": job_id, "status": "succeeded", "model": "base-model",
                             "fine_tuned_model": "ft:base-model:demo", "trained_tokens": 51_000})
        self.now, self.pauses = 0.0, []

    def fetch(self, job_id):
        return self.replies.pop(0)

    def sleep(self, seconds):
        self.pauses.append(seconds)
        self.now += seconds


def main() -> None:
    parts = split(synthetic_items(300, seed=2), {"train": 0.8, "validation": 0.2}, seed=2)
    folder = Path(tempfile.mkdtemp(prefix="day23-"))
    for name, records in parts.items():
        examples = build_examples(records, system=SYSTEM, prompt="{text}", answer="Price is ${price:.2f}")
        write_jsonl(folder / f"{name}.jsonl", examples)
    print("example line:", (folder / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])

    report = validate_file(folder / "train.jsonl")
    print("\n== a clean file ==\n" + report.format())
    # 8.0 is a made-up price per million tokens. Use your provider's current price for your model.
    print(f"estimated cost for 3 epochs at a made-up $8.00 per million tokens: ${report.cost(3, 8.0):.2f}")

    broken = folder / "broken.jsonl"
    lines = (folder / "train.jsonl").read_text(encoding="utf-8").splitlines()[:12]
    lines[2] = lines[2][:40]  # a cut-off line
    lines[4] = json.dumps({"messages": [{"role": "user", "content": "no answer here"}]})
    lines[6] = lines[1]  # a repeat
    lines[8] = json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
                                        {"role": "user", "content": "left hanging"}]})
    broken.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n== the same file after some damage ==\n" + validate_file(broken).format())

    provider = PretendProvider("ftjob-demo")
    print("\n== following a job (the pauses are scripted, the demo does not really wait) ==")
    state = wait("ftjob-demo", provider.fetch, interval=10, max_interval=60, on_update=lambda s: print(" ", format_state(s)),
                 sleep=provider.sleep, clock=lambda: provider.now)
    print("pauses between polls:", provider.pauses)
    print("use this model:", state.fine_tuned_model)


if __name__ == "__main__":
    main()
