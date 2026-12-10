# Day 14: Code-translation harness (Python to C++ or Rust, built and timed in a sandbox)

A self-contained snapshot. This is a new feature that does not extend Day 13's `connect4` code, so nothing is carried forward from Day 13. The one borrowed file is the one it imports: the Day 1 chat client (`llm/client.py`), with a short `llm/__init__.py`. Nothing here needs `pip install`; the demo and the real-compiler tests need `g++` (or `clang++`) and `rustc` on PATH, and the tests that need one skip when it is missing.

## What was built

- `src/genai30/codegen/languages.py` (62 lines): a language is data: build command, how to start the result, fence labels
- `src/genai30/codegen/sandbox.py` (157 lines, standard library only): build and run in a throwaway directory with a timeout, a stripped environment, output and memory caps, and a process-group kill
- `src/genai30/codegen/translate.py` (70 lines): the prompt, and finding the code in a reply
- `src/genai30/codegen/report.py` (81 lines): `Report`, the output comparison, the table
- `src/genai30/codegen/harness.py` (101 lines): run the Python reference, check a translation, and send a failure back to the model
- `src/genai30/codegen/__main__.py` (82 lines): `python -m genai30.codegen`
- `tests/test_day14_code_translation.py`: 134 tests

## How to run

```bash
# from the repository root
pytest Day-14             # 134 tests, all offline (9 need a real g++ or rustc and skip without one)

python Day-14/demo.py     # offline demo with scripted stand-in "models"
cd Day-14/src && python -m genai30.codegen ../../prog.py --to cpp --translation ../../prog.cpp
```

## What I learned

- Compare all the output: the naive translation got the heavy computation right and failed only on `//` with negative numbers.
- A translation is judged in order: it builds, it prints the same, and only then is it fast. A wrong program gets no speed-up.
- A timeout has to kill the whole process group, or a child the program started keeps running.
- The sandbox is a guard rail, not a security boundary. Run code you do not trust in a container.

More detail: [days/day14_code_translation/README.md](../days/day14_code_translation/README.md)
