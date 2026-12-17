"""Offline demo: build batch files, fake the provider's answers, parse them and retry what expired.

Run: python Day-21/demo.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.batch import build_requests, match, retry_requests, write_batches  # noqa: E402

PRODUCTS = ["kettle", "desk lamp", "travel mug", "garden hose", "notebook"]


def answer(custom_id, text, finish="stop"):
    body = {"choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8}}
    return {"custom_id": custom_id, "response": {"status_code": 200, "body": body}, "error": None}


def main() -> None:
    requests = build_requests([{"id": name.replace(" ", "-"), "prompt": f"One-line pitch for a {name}."}
                               for name in PRODUCTS], "your-model", system="You write short product copy.")
    with tempfile.TemporaryDirectory() as folder:
        for path in write_batches(folder, requests, max_requests=3):
            print(f"{path.name}: {len(path.read_text(encoding='utf-8').splitlines())} requests")

    # What a provider might return: out of order, one cut off, one rejected, one expired, one absent.
    first_run = [
        answer("travel-mug", "Coffee that stays hot past your second meeting."),
        answer("kettle", "Boils before you find the", finish="length"),
        {"custom_id": "desk-lamp", "response": {"status_code": 400, "body": {"error": {"message": "bad setting"}}}},
        {"custom_id": "garden-hose", "response": None,
         "error": {"code": "batch_expired", "message": "not run in time"}},
    ]
    report = match(requests, first_run)
    print("--- first run ---", report.format(), sep="\n")
    again = retry_requests(requests, report)
    print("retry:", ", ".join(request["custom_id"] for request in again))

    second_run = [answer(request["custom_id"], "Answered on the second try.") for request in again]
    print("--- both runs together ---", match(requests, first_run + second_run).format(), sep="\n")


if __name__ == "__main__":
    main()
