# Day 14: Code-translation harness (Python to C++ or Rust, built and timed in a sandbox)

**Course link:** Week 4, Days 3-5 (code generation: have models rewrite Python in a faster language, then compile it and compare).

## What I built

A new package, `src/genai30/codegen/`, that reuses the Day 1 `ChatClient`. Like Day 13, the score is objective: a translation is right if the program prints what the Python program prints, so no judge model is needed.

- `languages.py` (62 lines): a language is data (the build command, how to start the result, the fence labels a reply may use). Python is the reference, C++ and Rust are the targets.
- `sandbox.py` (157 lines, standard library only): `build_and_run` builds and runs a program in a throwaway directory, with a timeout.
- `translate.py` (70 lines): the prompt, and `extract_code`, which finds the code in a reply.
- `report.py` (81 lines): `Report` (status, times, speed-up), `first_difference` (the output comparison) and `format_table`.
- `harness.py` (101 lines): `run_reference`, `evaluate`, and `translate_and_check`, the loop that sends a failure back to the model.
- `__main__.py` (82 lines): `python -m genai30.codegen`.

Details:

- The Python program runs first, and its stdout is the answer key. If it does not run, nothing else happens and no model is called. A missing compiler is also found before any model call.
- Each build and each run is a subprocess in a fresh temporary directory that is deleted afterwards. It has a time limit, an environment with only `PATH` and a few similar variables (so a program cannot read `OPENAI_API_KEY`), a cap on the size of files it can write and on the memory it can use (POSIX only), and the whole process group is killed at the end, so a program cannot leave a child running.
- Output goes to files, not pipes, and only the first MB is read. A program that prints forever fills a capped file instead of this process's memory.
- The model is asked for one fenced block labelled with the language. `extract_code` takes the last block with that label, else the last block with no label, else the whole reply when it has no fences at all. A reply that only has blocks in other languages is "no code" and is asked again, not guessed at.
- The prompt names the two differences that wreck most translations: Python integers never overflow, and its `//` and `%` round towards negative infinity.
- A failed attempt goes back to the model with its own reply and the reason: the compiler's last lines, the exit code and stderr, "too slow", or the first line of output that differs. `--repairs` (default 1) sets how often.
- Output is compared line by line, ignoring blank lines at the end and the amount of white space in a line. `--rel-tol` lets numbers differ slightly; it is 0 by default.
- Only a correct translation gets a speed-up. The time is the fastest of `--repeats` runs (default 3) of the built program, not counting the build, which is kept separately in `Report.compile_seconds`.
- A failed model call (`LLMError`) is not a failed translation. In a comparison it shows as `error: ...` in that model's row and the other models still run.

134 new tests, all offline. 125 of them need no compiler: they use a stand-in language whose "compiler" is Python's own syntax check. The other 9 use a real `g++` or `rustc` and are skipped when that tool is missing. A few that check process groups and memory limits only run on Linux. They cover reading replies, the timeout, killing child processes, the stripped environment, the output and memory caps, every failure status, the retry conversation and the command line. I also broke the code on purpose in 19 places (the process-group kill, the environment, taking the slowest run instead of the fastest, the memory limit, which block wins, the unclosed-fence rule, the line-count check, the tolerance rule, the speed-up ratio, not sending the failure back, not stopping after a success, and more) and each break made a test fail.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day14_code_translation.py
python days/day14_code_translation/demo.py     # offline: scripted stand-in "models", real g++ and rustc

# check a translation you already have (no model): build it, run it, compare, time it
python -m genai30.codegen prog.py --to cpp --translation prog.cpp

# ask models, and compare them in one table (local Ollama here; keys for other providers come from the environment as on Day 1)
python -m genai30.codegen prog.py --to rust --model ollama:<model> --model openrouter:<model> --repairs 2 --temperature 0
```

The demo has three stand-in models translate a program (the longest Collatz chain below 100,000, then a sum that uses `//` on negative numbers). This is its output from my run; the times depend on the machine:

```
Model      Result        Tries  Python s  Translation s  Speedup
---------  ------------  -----  --------  -------------  -------
careful    ok            1      0.719     0.035          20.8x
forgetful  ok            2      0.719     0.034          21.2x
naive      wrong_output  2      -         -              -

Why the naive model is marked wrong (it only differs on negative numbers):
  line 2: expected '-50000', got '-7142'
```

The "forgetful" model's first reply was missing a semicolon, and it was told `error: expected ';' before '}' token`. I did not run this day against a real model, so it says nothing about how well any model translates. The stand-ins show what the harness does with replies. A self-contained snapshot lives in [`Day-14/`](../../Day-14/README.md).

## Limits

- The sandbox is a guard rail, not a security boundary. The program can still read any file the user can read, and use the network; memory and file-size caps need POSIX, and on macOS the memory cap may not be enforced. Run code you do not trust in a container or a virtual machine.
- The time includes starting the process. For a program that runs in a few milliseconds the ratio means little; use a workload that takes about a second in Python.
- Only stdout is compared; stderr is ignored. Both programs must exit with code 0: the Python program has to, or there is no answer key, and a translation that exits with anything else is a `runtime_error` even if its output is right.

## What I learned

- Compare all the output. The naive translation got the heavy computation (the first line) right and failed only on `//` with negative numbers, so a check of the first line, or a comparison of the final result only, would have passed it. Telling the model about integer width and rounding up front is cheap, but the test is what catches it.
- A translation is judged on three things in order: it builds, it prints the same, and only then it is fast. Reporting a speed-up for a wrong program would reward the wrong thing.
- A build message can run to thousands of lines, so only the last 12 lines (at most 1500 characters) go back to the model. I chose that without measuring it against a real model, so it is a setting to revisit once I run this on a real model.
- A timeout has to kill the whole process group, not just the process that was started: when I replaced the group kill with a plain kill, the test that starts a child process failed, because the child kept running.
- A failed call to the model and a bad translation are different results, so they are kept apart (as on Days 12 and 13).
