"""An Elo leaderboard, offline. Usage: python demo.py

Part 1 runs real battles through the code with three scripted "models" and a scripted judge, so it shows the
plumbing, not how good any real model is. Part 2 simulates battles between players of known strength, to show
what changes the rating ranges: with a fixed K, more battles do not narrow them, but a smaller K does.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.leaderboard import (Battle, bootstrap, expected_score, format_leaderboard, leaderboard, run_battles)
from genai30.llm.client import ChatClient, fake_transport

PROMPTS = {"What is 17 + 25?": "42", "What is 9 * 8?": "72", "What is 100 - 58?": "42"}


def scripted_model(answers: dict) -> ChatClient:
    def transport(url, headers, payload):
        question = payload["messages"][-1]["content"]
        return {"choices": [{"message": {"content": answers.get(question, "I am not sure.")}}]}

    return ChatClient("ollama", transport=transport)


def scripted_judge(url, headers, payload):
    body = json.loads(payload["messages"][-1]["content"])
    right = PROMPTS[body["question"]]
    a, b = right in body["answer_a"], right in body["answer_b"]
    winner = "tie" if a == b else ("A" if a else "B")
    return {"choices": [{"message": {"content": json.dumps({"winner": winner})}}]}


def show(title: str, battles: list, k: float = 32) -> None:
    print(f"== {title}: {len(battles)} battles, K={k} ==")
    print(format_leaderboard(leaderboard(battles, k), bootstrap(battles, k=k)), end="\n\n")


def simulate(strengths: dict, count: int, seed: int = 7) -> list:
    """Draw winners with the odds Elo itself assumes for these true strengths (no ties)."""
    rng = random.Random(seed)
    battles = []
    for _ in range(count):
        one, two = rng.sample(sorted(strengths), 2)
        wins = rng.random() < expected_score(strengths[one], strengths[two])
        battles.append(Battle(one, two, "a" if wins else "b"))
    return battles


def main() -> int:
    clients = {
        "careful": scripted_model(PROMPTS),
        "patchy": scripted_model({"What is 17 + 25?": "42"}),
        "unsure": ChatClient("ollama", transport=fake_transport("I am not sure.")),
    }
    battles, skipped = run_battles(PROMPTS, clients, ChatClient("ollama", transport=scripted_judge))
    show("Scripted models, scripted judge", battles)
    if skipped:
        print("\n".join(skipped), file=sys.stderr)

    strengths = {"strong": 1650, "middle": 1500, "weak": 1350}
    print(f"True strengths in the simulation: {strengths}\n")
    for count, k in ((60, 32), (3000, 32), (3000, 4)):
        show("Simulated", simulate(strengths, count), k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
