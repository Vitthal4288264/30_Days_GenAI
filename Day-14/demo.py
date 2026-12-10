"""Code translation, offline. Usage: python demo.py   (needs g++ or clang++, and rustc for the last part)

The "models" here are scripted stand-ins, written into this file, so the output shows how the harness reads replies,
builds and runs the code, compares output and sends a failure back. It says nothing about how well a real LLM
translates. To try a real one: python -m genai30.codegen prog.py --to cpp --model ollama:<model>
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.codegen import (CPP, RUST, NoCode, build_messages, evaluate, extract_code, format_table, run_reference,
                             translate_and_check)
from genai30.llm.client import ChatClient

PYTHON_SOURCE = """
def chain_length(n):
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps

best, best_n = 0, 1
for n in range(1, 100000):
    steps = chain_length(n)
    if steps > best:
        best, best_n = steps, n
print(best_n, best)
print(sum((n - 50000) // 7 for n in range(100000)))
"""

CPP_HEAD = """#include <iostream>
int main() {
    long long best = 0, best_n = 1;
    for (long long n = 1; n < 100000; ++n) {
        long long x = n, steps = 0;
        while (x != 1) { x = (x % 2 == 0) ? x / 2 : 3 * x + 1; ++steps; }
        if (steps > best) { best = steps; best_n = n; }
    }
    std::cout << best_n << " " << best << "\\n";
    long long total = 0;
    for (long long n = 0; n < 100000; ++n) {
"""
CPP_TAIL = """    }
    std::cout << total << "\\n";
}
"""
CPP_FLOOR = "        long long d = n - 50000, q = d / 7;\n        if (d % 7 != 0 && d < 0) --q;  // Python's // rounds down\n        total += q;\n"
CPP_TRUNCATED = "        total += (n - 50000) / 7;  // C++ rounds towards zero, Python rounds down\n"
CPP_GOOD = CPP_HEAD + CPP_FLOOR + CPP_TAIL
CPP_NAIVE = CPP_HEAD + CPP_TRUNCATED + CPP_TAIL
CPP_MISSING_SEMICOLON = CPP_GOOD.replace("++steps; }", "++steps }")

RUST_GOOD = """fn main() {
    let (mut best, mut best_n) = (0u32, 1u64);
    for n in 1..100000u64 {
        let (mut x, mut steps) = (n, 0u32);
        while x != 1 { x = if x % 2 == 0 { x / 2 } else { 3 * x + 1 }; steps += 1; }
        if steps > best { best = steps; best_n = n; }
    }
    println!("{} {}", best_n, best);
    let total: i64 = (0..100000i64).map(|n| (n - 50000).div_euclid(7)).sum();
    println!("{}", total);
}
"""


def block(code: str, label: str = "cpp") -> str:
    return f"Here is the translation.\n```{label}\n{code}```\n"


def scripted_model(replies, log=None) -> ChatClient:
    """A client that gives its replies in order and repeats the last one. ``log`` collects each request's messages."""
    replies, state = list(replies), {"calls": 0}

    def transport(url, headers, payload):
        if log is not None:
            log.append(copy.deepcopy(payload["messages"]))  # a copy: the harness keeps adding to its own list
        reply = replies[min(state["calls"], len(replies) - 1)]
        state["calls"] += 1
        return {"choices": [{"message": {"content": reply}}]}

    return ChatClient("ollama", transport=transport)


def main() -> int:
    if CPP.tool() is None:
        print("This demo needs a C++ compiler (g++, clang++ or c++) on PATH.")
        return 0

    print("== 1. The Python program runs first; its output is the answer key ==")
    reference = run_reference(PYTHON_SOURCE, repeats=2)
    print(f"output: {reference.final.stdout.split()}   best of 2 runs: {reference.seconds:.2f}s\n")

    print("== 2. What a model is sent ==")
    system, user = (m["content"] for m in build_messages(PYTHON_SOURCE, CPP))
    print(system + "\n\n" + user.splitlines()[0] + " ... then the program, in a ```python block\n")

    print("== 3. How replies are read: the last block with the right label, and nothing is guessed ==")
    cases = [
        ("two C++ blocks", block("int a;\n") + "Or:\n" + block("int b;\n"), CPP),
        ("Python, then Rust", "```python\nprint(1)\n```\n```rust\nfn main() {}\n```", RUST),
        ("only Python", "```python\nprint(1)\n```", RUST),
        ("no code fence", "fn main() {}", RUST),
    ]
    for what, reply, language in cases:
        try:
            shown = repr(extract_code(reply, language))
        except NoCode as problem:
            shown = f"refused: {problem}"
        print(f"  {what:18} -> {shown}")
    print()

    print("== 4. Three stand-in models translate it to C++ (a failed attempt goes back with the reason) ==")
    sent = []
    models = {
        "careful": scripted_model([block(CPP_GOOD)]),
        "forgetful": scripted_model([block(CPP_MISSING_SEMICOLON), block(CPP_GOOD)], sent),
        "naive": scripted_model([block(CPP_NAIVE)]),
    }
    rows = {name: translate_and_check(client, PYTHON_SOURCE, CPP, reference=reference, repeats=2)
            for name, client in models.items()}
    print(format_table(rows))
    print("\nWhat the forgetful model was told after its first reply:")
    print("  " + sent[1][-1]["content"].splitlines()[0])
    print("  " + "\n  ".join(line for line in sent[1][-1]["content"].splitlines()[1:] if "error" in line)[:300])
    print("\nWhy the naive model is marked wrong (it only differs on negative numbers):")
    print("  " + rows["naive"][-1].report.detail)

    print("\n== 5. The same program in Rust, from a stand-in that gets it right ==")
    if RUST.tool() is None:
        print("rustc is not on PATH, so this part is skipped.")
    else:
        print(evaluate(RUST_GOOD, RUST, reference, repeats=2).summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
