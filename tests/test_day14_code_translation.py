import copy
import dataclasses
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

import genai30.codegen.__main__ as cli
from genai30.codegen import (CPP, LANGUAGES, PYTHON, RUST, STATUSES, TARGETS, Attempt, NoCode, ReferenceFailed, Report,
                             ToolMissing, Translation, build_and_run, build_messages, evaluate, extract_code, feedback,
                             first_difference, format_table, get_language, run_reference, translate_and_check)
from genai30.codegen.languages import Language
from genai30.llm.client import ChatClient, LLMError

# A stand-in for a compiled language that needs no compiler: "building" is Python's own syntax check
# (py_compile), so a syntax error is a compile error and the rest of the harness behaves as it does for g++ or rustc.
FAKE = Language(
    "fake", "Fake", "main.py", (sys.executable,), ("fake",),
    build=lambda tool, src, out: [tool, "-m", "py_compile", str(src)],
    launch=lambda tool, src, out: [tool, "-I", str(src)],
    notes="Plain Python.",
)
FAKE_CPP = dataclasses.replace(FAKE, key="cpp", name="C++", fences=("cpp", "c++"))  # the CLI only knows real languages

PROGRAM = "import sys\nnums = [int(x) for x in sys.stdin.read().split()]\nprint(sum(nums))\nprint(max(nums))\n"
STDIN = "3 9 4\n"  # PROGRAM prints 16, then 9
SYNTAX_ERROR = "print('missing bracket'\n"

has_gpp = CPP.tool() is not None
has_rustc = RUST.tool() is not None
needs_gpp = pytest.mark.skipif(not has_gpp, reason="no C++ compiler on PATH")
needs_rustc = pytest.mark.skipif(not has_rustc, reason="rustc not on PATH")
needs_linux = pytest.mark.skipif(sys.platform != "linux", reason="needs /proc and enforced RLIMIT_AS")


def py(code: str) -> str:
    return code.strip() + "\n"


def fenced(code: str, label: str = "fake") -> str:
    return f"Here you go.\n```{label}\n{code.strip()}\n```\nThat is all."


def scripted(replies, log=None) -> ChatClient:
    """A client that gives the next reply on each call; ``log`` gets a snapshot of every request payload."""
    answers = iter(replies)

    def transport(url, headers, payload):
        if log is not None:
            log.append(copy.deepcopy(payload))  # the harness keeps adding to its message list
        return {"choices": [{"message": {"content": next(answers)}}]}

    return ChatClient("ollama", transport=transport)


def failing_client() -> ChatClient:
    def transport(url, headers, payload):
        raise LLMError("could not reach the server")

    return ChatClient("ollama", transport=transport)


@pytest.fixture(scope="module")
def reference():
    return run_reference(PROGRAM, STDIN, repeats=1)


def alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"  # a zombie is dead, it only waits to be reaped
    except OSError:
        return False


def gone_soon(pid: int, wait: float = 3.0) -> bool:
    end = time.time() + wait
    while time.time() < end:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return not alive(pid)


# ---------------------------------------------------------------- languages


@pytest.mark.parametrize("name, key", [("cpp", "cpp"), ("C++", "cpp"), ("CXX", "cpp"), ("rust", "rust"), ("RS", "rust"),
                                       ("python", "python"), ("py", "python")])
def test_get_language_accepts_names_and_aliases(name, key):
    assert get_language(name).key == key


def test_unknown_language_lists_the_choices():
    with pytest.raises(ValueError, match="cobol.*cpp.*python.*rust"):
        get_language("cobol")


def test_python_is_the_reference_not_a_target():
    assert TARGETS == ["cpp", "rust"]
    assert set(LANGUAGES) == {"python", "cpp", "rust"}


def test_build_commands_use_optimisation_and_the_given_paths():
    assert CPP.build("g++", Path("a.cpp"), Path("out")) == ["g++", "-O2", "-std=c++17", "-o", "out", "a.cpp"]
    assert RUST.build("rustc", Path("a.rs"), Path("out")) == ["rustc", "-O", "--edition", "2021", "-o", "out", "a.rs"]
    assert PYTHON.build is None
    assert CPP.launch("g++", Path("a.cpp"), Path("out")) == ["out"]


def test_tool_is_the_first_installed_one(monkeypatch):
    lang = Language("x", "X", "x.x", ("nope-1", "nope-2", "here"), ("x",), None, lambda t, s, o: [t])
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}" if name in ("nope-2", "here") else None)
    assert lang.tool() == "/bin/nope-2"
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert lang.tool() is None


# ---------------------------------------------------------------- finding the code in a reply


def test_extract_takes_the_block_with_the_language_label():
    assert extract_code("Sure!\n```cpp\nint main() {}\n```\nDone.", CPP) == "int main() {}\n"


def test_extract_last_labelled_block_wins():
    reply = "First try:\n```cpp\nint a;\n```\nBetter:\n```cpp\nint b;\n```"
    assert extract_code(reply, CPP) == "int b;\n"


def test_extract_labelled_block_beats_a_later_unlabelled_one():
    assert extract_code("```cpp\nint a;\n```\nOutput:\n```\n42\n```", CPP) == "int a;\n"


def test_extract_falls_back_to_an_unlabelled_block():
    assert extract_code("```\nfn main() {}\n```", RUST) == "fn main() {}\n"


def test_extract_ignores_blocks_in_other_languages_when_the_right_one_exists():
    reply = "Your Python:\n```python\nprint(1)\n```\nMine:\n```rust\nfn main() {}\n```"
    assert extract_code(reply, RUST) == "fn main() {}\n"


def test_extract_refuses_when_only_other_languages_are_present():
    with pytest.raises(NoCode, match="no Rust code block.*python"):
        extract_code("```python\nprint(1)\n```", RUST)


@pytest.mark.parametrize("label", ["cpp", "c++", "CPP", "cxx", "cpp  "])
def test_extract_accepts_the_usual_labels_for_cpp(label):
    assert extract_code(f"```{label}\nint x;\n```", CPP) == "int x;\n"


def test_extract_accepts_rs_for_rust():
    assert extract_code("```rs\nfn main() {}\n```", RUST) == "fn main() {}\n"


def test_extract_with_no_fences_uses_the_whole_reply():
    assert extract_code("  fn main() {}  \n\n", RUST) == "fn main() {}\n"


def test_extract_keeps_a_block_the_reply_never_closed():
    assert extract_code("```cpp\nint main() {\n  return 0;\n", CPP) == "int main() {\n  return 0;\n"


@pytest.mark.parametrize("reply", ["```cpp\n\n```", "```cpp\n   \n```", "", "   \n", None])
def test_extract_refuses_empty_code(reply):
    with pytest.raises(NoCode, match="empty"):
        extract_code(reply, CPP)


def test_extract_keeps_inner_blank_lines_and_indentation():
    assert extract_code("```cpp\nint f() {\n\n    return 1;\n}\n```", CPP) == "int f() {\n\n    return 1;\n}\n"


# ---------------------------------------------------------------- the prompt


def test_prompt_is_a_system_and_a_user_message():
    messages = build_messages("print(1)\n", CPP)
    assert [m["role"] for m in messages] == ["system", "user"]


def test_prompt_names_the_language_the_label_and_the_build_flags():
    system = build_messages("print(1)", CPP)[0]["content"]
    assert "C++" in system and "`cpp`" in system and "-O2 -std=c++17" in system
    assert "Rust" in build_messages("print(1)", RUST)[0]["content"]
    assert "--edition 2021" in build_messages("print(1)", RUST)[0]["content"]


def test_prompt_warns_about_integer_width_and_division():
    system = build_messages("print(1)", RUST)[0]["content"]
    assert "never overflow" in system and "negative infinity" in system


def test_prompt_carries_the_python_source_in_a_python_block():
    user = build_messages("\n\nprint(1)\n\n", CPP)[1]["content"]
    assert user.endswith("```python\nprint(1)\n```")
    assert user.startswith("Translate this Python program to C++.")


# ---------------------------------------------------------------- the sandbox


def run_py(code: str, stdin: str = "", **options):
    return build_and_run(PYTHON, py(code), stdin, **options)


def test_run_captures_output_and_exit_code():
    execution = run_py("import sys\nprint('out')\nprint('err', file=sys.stderr)")
    assert execution.status == "ok"
    assert execution.final.stdout == "out\n" and execution.final.stderr == "err\n" and execution.final.returncode == 0
    assert execution.build is None and len(execution.runs) == 1


def test_run_passes_stdin():
    assert run_py("print(input()[::-1])", "abc\n").final.stdout == "cba\n"


def test_nonzero_exit_is_a_runtime_error_with_stderr():
    execution = run_py("import sys\nsys.exit('boom')")
    assert execution.status == "runtime_error"
    assert execution.final.returncode == 1 and "boom" in execution.final.stderr
    assert execution.seconds is None


def test_timeout_kills_the_program():
    started = time.perf_counter()
    execution = run_py("while True:\n    pass", run_timeout=0.5)
    assert execution.status == "timeout"
    assert execution.final.timed_out and execution.final.returncode is None
    assert 0.5 <= execution.final.seconds < 5 and time.perf_counter() - started < 5


@needs_linux
def test_timeout_kills_child_processes_too():
    code = "import subprocess, time\nprint(subprocess.Popen(['sleep', '30']).pid, flush=True)\ntime.sleep(30)"
    execution = run_py(code, run_timeout=1.0)
    assert execution.status == "timeout"
    assert gone_soon(int(execution.final.stdout))


@needs_linux
def test_nothing_is_left_running_after_a_normal_exit_either():
    execution = run_py("import subprocess\nprint(subprocess.Popen(['sleep', '30']).pid, flush=True)")
    assert execution.status == "ok"
    assert gone_soon(int(execution.final.stdout))


def test_the_program_does_not_see_api_keys_or_the_real_home(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    execution = run_py("import os\nprint(os.environ.get('OPENAI_API_KEY'), os.environ.get('PYTHONPATH'))\n"
                       "print(os.environ['HOME'] == os.getcwd().rsplit('/', 1)[0], 'PATH' in os.environ)")
    assert execution.final.stdout == "None None\nTrue True\n"


def test_each_run_has_its_own_directory_that_is_deleted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    execution = run_py("import os\nopen('note.txt', 'w').write('hi')\nprint(os.getcwd())")
    directory = Path(execution.final.stdout.strip())
    assert not directory.exists() and not (tmp_path / "note.txt").exists()
    assert directory.name == "work" and directory.parent.name.startswith("genai30-")


def test_output_is_capped_and_marked_truncated():
    execution = run_py("print('x' * 200000)", max_output=1000)
    assert execution.final.truncated and len(execution.final.stdout) == 1000


def test_exactly_max_output_is_not_truncated():
    execution = run_py("import sys\nsys.stdout.write('x' * 1000)", max_output=1000)
    assert not execution.final.truncated and len(execution.final.stdout) == 1000


@needs_linux
def test_a_program_that_prints_forever_is_stopped_and_cannot_fill_memory():
    execution = run_py("while True:\n    print('x' * 1000)", run_timeout=10, max_output=5000)
    assert execution.status != "ok" and execution.final.truncated
    assert len(execution.final.stdout) == 5000 and execution.final.seconds < 8


@needs_linux
def test_memory_limit_applies_to_the_run():
    execution = run_py("data = bytearray(2 * 1024 ** 3)\nprint('allocated')", memory_mb=256)
    assert execution.status == "runtime_error" and "MemoryError" in execution.final.stderr


def test_repeats_run_the_program_again_with_the_same_input():
    execution = run_py("print(input())", "same\n", repeats=3)
    assert [run.stdout for run in execution.runs] == ["same\n"] * 3
    assert execution.seconds == min(run.seconds for run in execution.runs)


def test_repeats_stop_at_the_first_failure():
    code = ("import os\nn = int(open('n').read()) + 1 if os.path.exists('n') else 1\nopen('n', 'w').write(str(n))\n"
            "raise SystemExit(3 if n == 2 else 0)")
    execution = run_py(code, repeats=5)
    assert len(execution.runs) == 2 and execution.status == "runtime_error" and execution.seconds is None


def test_a_build_error_is_a_compile_error_and_nothing_runs():
    execution = build_and_run(FAKE, SYNTAX_ERROR)
    assert execution.status == "compile_error" and execution.runs == ()
    assert execution.final is execution.build and "SyntaxError" in execution.final.stderr
    assert execution.seconds is None


def test_a_good_build_is_timed_and_then_run():
    execution = build_and_run(FAKE, "print('hi')\n")
    assert execution.status == "ok" and execution.build.ok and execution.build.seconds > 0
    assert execution.final.stdout == "hi\n"


def test_a_build_that_never_finishes_is_killed():
    hang = dataclasses.replace(FAKE, build=lambda tool, src, out: [tool, "-c", "import time; time.sleep(30)"])
    execution = build_and_run(hang, "print(1)", build_timeout=0.5)
    assert execution.status == "compile_error" and execution.build.timed_out and execution.runs == ()


def test_a_program_that_cannot_be_started_is_a_runtime_error_not_a_crash():
    nothing_built = dataclasses.replace(FAKE, build=lambda tool, src, out: [tool, "-c", "pass"],
                                        launch=lambda tool, src, out: [str(out)])
    execution = build_and_run(nothing_built, "print(1)")
    assert execution.status == "runtime_error" and execution.final.returncode == 127
    assert "could not start" in execution.final.stderr


def test_a_missing_compiler_is_a_setup_error_with_the_choices(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(ToolMissing, match="C\\+\\+ needs one of g\\+\\+, clang\\+\\+, c\\+\\+"):
        build_and_run(CPP, "int main() {}")


def test_non_utf8_output_does_not_break_the_run():
    assert run_py("import sys\nsys.stdout.buffer.write(b'ok \\xff')").final.stdout == "ok \ufffd"


# ---------------------------------------------------------------- comparing output


def test_identical_output_has_no_difference():
    assert first_difference("1\n2\n", "1\n2\n") is None


def test_trailing_blank_lines_and_spacing_do_not_matter():
    assert first_difference("1  2\n3\n\n\n", " 1 2 \n3") is None
    assert first_difference("a\r\nb\r\n", "a\nb\n") is None


def test_a_different_value_names_the_line():
    assert first_difference("1\n2\n3\n", "1\n2\n4\n") == "line 3: expected '3', got '4'"


def test_a_different_number_of_values_on_a_line_is_a_difference():
    assert first_difference("1 2\n", "1\n") == "line 1: expected '1 2', got '1'"


def test_missing_and_extra_lines_are_differences():
    assert first_difference("1\n2\n", "1\n") == "expected 2 lines of output, got 1"
    assert first_difference("1\n", "1\n2\n") == "expected 1 lines of output, got 2"


def test_a_blank_line_in_the_middle_is_not_ignored():
    assert first_difference("a\n\nb\n", "a\nb\n") is not None


def test_empty_outputs_match_and_empty_against_something_does_not():
    assert first_difference("", "\n\n") is None
    assert first_difference("", "x\n") == "expected 0 lines of output, got 1"


def test_a_long_line_is_cut_in_the_message():
    message = first_difference("a" * 300, "b" * 300)
    assert len(message) < 200 and message.startswith("line 1: expected 'aaa")


def test_floats_must_match_exactly_unless_a_tolerance_is_given():
    assert first_difference("3.141592653\n", "3.14159\n") is not None
    assert first_difference("3.141592653\n", "3.14159\n", rel_tol=1e-5) is None
    assert first_difference("3.141592653\n", "3.14159\n", rel_tol=1e-9) is not None


def test_tolerance_is_relative_for_large_numbers_and_absolute_for_small_ones():
    assert first_difference("1e10", "1.0000001e10", rel_tol=1e-6) is None
    assert first_difference("1e10", "1.001e10", rel_tol=1e-6) is not None
    assert first_difference("0.0000001", "0.0000002", rel_tol=1e-3) is None


def test_tolerance_never_applies_to_words_and_nan_matches_only_itself():
    assert first_difference("abc", "abd", rel_tol=0.5) is not None
    assert first_difference("nan", "nan", rel_tol=1e-9) is None
    assert first_difference("nan", "1", rel_tol=1e-9) is not None


# ---------------------------------------------------------------- the report and the table


def test_speedup_is_python_time_over_translation_time():
    report = Report("ok", python_seconds=2.0, native_seconds=0.05)
    assert report.speedup == pytest.approx(40.0)
    assert report.summary() == "ok: Python 2.000s, translation 0.050s, 40.0x faster"


@pytest.mark.parametrize("report", [
    Report("wrong_output", python_seconds=2.0, native_seconds=0.05),  # a wrong program's speed is not a result
    Report("ok", python_seconds=2.0), Report("ok", native_seconds=0.1), Report("ok", python_seconds=1.0, native_seconds=0.0),
])
def test_no_speedup_without_two_times_and_a_correct_answer(report):
    assert report.speedup is None


def test_summary_of_a_failure_is_its_first_line():
    assert Report("compile_error", "main.cpp:3: error: x\n   3 | int y\n").summary() == "compile_error: main.cpp:3: error: x"
    assert Report("timeout").summary() == "timeout"


def test_the_statuses_are_the_ones_feedback_knows():
    assert set(STATUSES) - {"ok"} == {"wrong_output", "runtime_error", "timeout", "compile_error", "no_code"}
    for status in STATUSES[1:]:
        assert feedback(Report(status, "why"), CPP)


def attempt(status="ok", **times):
    return Attempt(Translation("reply", "code"), Report(status, **times))


def test_table_has_a_row_per_model_and_aligned_columns():
    table = format_table({
        "a": [attempt("compile_error"), attempt("ok", python_seconds=1.0, native_seconds=0.02)],
        "longer-name": [attempt("wrong_output")],
    })
    lines = table.splitlines()
    assert lines[0].split() == ["Model", "Result", "Tries", "Python", "s", "Translation", "s", "Speedup"]
    assert set(lines[1].replace(" ", "")) == {"-"}
    assert lines[2].split() == ["a", "ok", "2", "1.000", "0.020", "50.0x"]
    assert lines[3].split() == ["longer-name", "wrong_output", "1", "-", "-", "-"]
    assert all(line == line.rstrip() for line in lines)


def test_table_shows_a_model_that_errored_instead_of_hiding_it():
    table = format_table({"m": "could not reach http://localhost:11434/v1/chat/completions: connection refused and more"})
    row = table.splitlines()[2]
    assert row.startswith("m") and "error: could not reach" in row and len(row) < 120


# ---------------------------------------------------------------- one translation, checked


def test_a_correct_translation_is_ok_and_timed(reference):
    report = evaluate(PROGRAM, FAKE, reference, STDIN, repeats=2)
    assert report.status == "ok" and report.detail == ""
    assert report.python_seconds == reference.seconds and report.native_seconds > 0 and report.compile_seconds > 0
    assert report.speedup == pytest.approx(report.python_seconds / report.native_seconds)


def test_wrong_output_names_the_first_line_that_differs(reference):
    report = evaluate("print(16)\nprint(10)", FAKE, reference, STDIN, repeats=1)
    assert report.status == "wrong_output" and report.detail == "line 2: expected '9', got '10'"
    assert report.native_seconds is None


def test_no_output_at_all_is_wrong_output(reference):
    assert evaluate("pass", FAKE, reference, STDIN, repeats=1).detail == "expected 2 lines of output, got 0"


def test_the_translation_gets_the_same_stdin(reference):
    assert evaluate(PROGRAM, FAKE, reference, "1 1\n", repeats=1).status == "wrong_output"  # reference ran on STDIN


def test_a_compile_error_carries_the_compiler_message(reference):
    report = evaluate(SYNTAX_ERROR, FAKE, reference, STDIN, repeats=1)
    assert report.status == "compile_error" and "SyntaxError" in report.detail and report.python_seconds is None


def test_a_build_that_times_out_is_a_compile_error(reference):
    hang = dataclasses.replace(FAKE, build=lambda tool, src, out: [tool, "-c", "import time; time.sleep(30)"])
    report = evaluate("print(1)", hang, reference, STDIN, repeats=1, build_timeout=0.5)
    assert report.status == "compile_error" and report.detail == "timed out"


def test_a_crash_reports_the_exit_code_and_message(reference):
    report = evaluate("import sys\nsys.exit('bad index')", FAKE, reference, STDIN, repeats=1)
    assert report.status == "runtime_error" and report.detail == "exit code 1: bad index"


def test_a_silent_failure_has_only_the_exit_code(reference):
    assert evaluate("raise SystemExit(3)", FAKE, reference, STDIN, repeats=1).detail == "exit code 3"


@needs_linux
def test_a_signal_is_named(reference):
    report = evaluate("import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)", FAKE, reference, STDIN, repeats=1)
    assert report.status == "runtime_error" and report.detail == "killed by signal 11"


def test_a_slow_translation_is_a_timeout(reference):
    report = evaluate("while True:\n    pass", FAKE, reference, STDIN, repeats=1, timeout=0.5)
    assert report.status == "timeout" and report.detail == "still running after 0.5s"


def test_a_long_error_is_cut_to_the_end_of_the_message(reference):
    code = "import sys\nsys.stderr.write('\\n'.join(f'line {i}' for i in range(500)))\nsys.exit(2)"
    report = evaluate(code, FAKE, reference, STDIN, repeats=1)
    assert "line 499" in report.detail and "line 100" not in report.detail and len(report.detail) < 300


def test_output_too_long_to_compare_is_wrong_output(reference):
    report = evaluate("print('x' * 1_200_000)", FAKE, reference, STDIN, repeats=1)
    assert report.status == "wrong_output" and "1 MB" in report.detail


def test_tolerance_reaches_the_comparison():
    ref = run_reference("print(3.14159265)", repeats=1)
    assert evaluate("print(3.14159)", FAKE, ref, repeats=1).status == "wrong_output"
    assert evaluate("print(3.14159)", FAKE, ref, repeats=1, rel_tol=1e-5).status == "ok"


# ---------------------------------------------------------------- the Python program itself


def test_reference_returns_the_answer_key_and_its_time():
    ref = run_reference(PROGRAM, STDIN, repeats=2)
    assert ref.final.stdout == "16\n9\n" and len(ref.runs) == 2 and ref.seconds > 0


@pytest.mark.parametrize("source, why", [
    ("raise ValueError('nope')", "(?s)exit code 1.*ValueError: nope"),
    ("import time\ntime.sleep(30)", "timed out after 0.5s"),
    ("print('x' * 1_500_000)", "more than the harness compares"),
    ("print(1", "SyntaxError"),
])
def test_a_python_program_that_does_not_run_cannot_be_the_answer_key(source, why):
    with pytest.raises(ReferenceFailed, match=why):
        run_reference(source, repeats=1, timeout=0.5)


# ---------------------------------------------------------------- what the model is told after a failure


def test_feedback_for_each_failure_names_the_problem_and_asks_for_the_whole_program():
    cases = {
        "no_code": ("no C++ code block", "I could not use your reply"),
        "compile_error": ("error: expected ';'", "does not compile"),
        "runtime_error": ("exit code 139", "fails when run"),
        "timeout": ("still running after 20s", "too slow"),
        "wrong_output": ("line 1: expected '4', got '5'", "not the Python program's output"),
    }
    for status, (detail, words) in cases.items():
        message = feedback(Report(status, detail), CPP)
        assert detail in message and words in message
        assert message.endswith("Reply with the complete corrected C++ program in one `cpp` block.")


# ---------------------------------------------------------------- the whole loop


def test_a_first_try_that_works_makes_one_call_and_one_attempt(reference):
    log = []
    attempts = translate_and_check(scripted([fenced(PROGRAM)], log), PROGRAM, FAKE, reference=reference, stdin=STDIN, repeats=1)
    assert len(attempts) == 1 and len(log) == 1 and attempts[0].report.status == "ok"
    assert attempts[0].translation.code == PROGRAM
    assert [m["role"] for m in log[0]["messages"]] == ["system", "user"]


def test_a_failure_goes_back_to_the_model_with_its_own_reply_and_the_reason(reference):
    log = []
    client = scripted([fenced(SYNTAX_ERROR), fenced(PROGRAM)], log)
    attempts = translate_and_check(client, PROGRAM, FAKE, reference=reference, stdin=STDIN, repeats=1)
    assert [a.report.status for a in attempts] == ["compile_error", "ok"]
    second = log[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[2]["content"] == fenced(SYNTAX_ERROR)
    assert "does not compile" in second[3]["content"] and "SyntaxError" in second[3]["content"]
    assert len(log[0]["messages"]) == 2  # the first request is a snapshot of what was sent then


def test_wrong_output_feedback_shows_the_first_difference(reference):
    log = []
    client = scripted([fenced("print(16)\nprint(10)"), fenced(PROGRAM)], log)
    attempts = translate_and_check(client, PROGRAM, FAKE, reference=reference, stdin=STDIN, repeats=1)
    assert attempts[-1].report.status == "ok"
    assert "line 2: expected '9', got '10'" in log[1]["messages"][-1]["content"]


def test_a_reply_without_usable_code_is_asked_again(reference):
    log = []
    client = scripted(["```python\nprint(1)\n```", fenced(PROGRAM)], log)
    attempts = translate_and_check(client, PROGRAM, FAKE, reference=reference, stdin=STDIN, repeats=1)
    assert [a.report.status for a in attempts] == ["no_code", "ok"]
    assert attempts[0].translation.code == "" and "no Fake code block" in attempts[0].report.detail
    assert "I could not use your reply" in log[1]["messages"][-1]["content"]


def test_it_stops_when_the_repairs_are_used_up(reference):
    log = []
    bad = [fenced(SYNTAX_ERROR)] * 3
    attempts = translate_and_check(scripted(bad, log), PROGRAM, FAKE, reference=reference, stdin=STDIN, repairs=2, repeats=1)
    assert len(attempts) == 3 and len(log) == 3 and attempts[-1].report.status == "compile_error"


def test_no_repairs_means_one_try(reference):
    log = []
    attempts = translate_and_check(scripted([fenced(SYNTAX_ERROR), fenced(PROGRAM)], log), PROGRAM, FAKE,
                                   reference=reference, stdin=STDIN, repairs=0, repeats=1)
    assert len(attempts) == 1 and len(log) == 1


def test_it_does_not_ask_again_after_a_success(reference):
    log = []
    translate_and_check(scripted([fenced(PROGRAM), fenced(SYNTAX_ERROR)], log), PROGRAM, FAKE,
                        reference=reference, stdin=STDIN, repairs=3, repeats=1)
    assert len(log) == 1


def test_options_go_to_every_request(reference):
    log = []
    translate_and_check(scripted([fenced(SYNTAX_ERROR), fenced(PROGRAM)], log), PROGRAM, FAKE, reference=reference,
                        stdin=STDIN, repeats=1, temperature=0.2)
    assert [payload["temperature"] for payload in log] == [0.2, 0.2]


def test_a_broken_python_program_is_found_before_any_model_call():
    log = []
    with pytest.raises(ReferenceFailed):
        translate_and_check(scripted(["x"], log), "raise SystemExit(1)", FAKE, repeats=1)
    assert log == []


def test_a_missing_compiler_is_found_before_any_model_call(monkeypatch):
    real = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None if name in CPP.tools else real(name, *a, **k))
    log = []
    with pytest.raises(ToolMissing):
        translate_and_check(scripted(["x"], log), PROGRAM, CPP, stdin=STDIN, repeats=1)
    assert log == []


def test_the_python_program_is_run_once_when_given_a_reference(reference, monkeypatch):
    import genai30.codegen.harness as harness

    monkeypatch.setattr(harness, "run_reference", lambda *a, **k: pytest.fail("ran the Python program again"))
    translate_and_check(scripted([fenced(PROGRAM)]), PROGRAM, FAKE, reference=reference, stdin=STDIN, repeats=1)


def test_the_python_program_is_run_when_no_reference_is_given():
    attempts = translate_and_check(scripted([fenced(PROGRAM)]), PROGRAM, FAKE, stdin=STDIN, repeats=1)
    assert attempts[0].report.status == "ok"


def test_a_failed_model_call_is_not_a_failed_translation(reference):
    with pytest.raises(LLMError, match="could not reach"):
        translate_and_check(failing_client(), PROGRAM, FAKE, reference=reference, stdin=STDIN, repeats=1)


# ---------------------------------------------------------------- the command line (a fake "C++" so it runs anywhere)


@pytest.fixture
def fake_cpp(monkeypatch):
    monkeypatch.setitem(LANGUAGES, "cpp", FAKE_CPP)


@pytest.fixture
def files(tmp_path):
    (tmp_path / "prog.py").write_text(PROGRAM)
    (tmp_path / "in.txt").write_text(STDIN)
    return tmp_path


def run_cli(files, *extra, build=None):
    args = [str(files / "prog.py"), "--stdin", str(files / "in.txt"), "--repeats", "1", *extra]
    return cli.main(args, build=build) if build else cli.main(args)


def test_cli_checks_a_translation_file_without_a_model(fake_cpp, files, capsys):
    (files / "prog.cpp").write_text(PROGRAM)
    assert run_cli(files, "--translation", str(files / "prog.cpp")) == 0
    assert capsys.readouterr().out.startswith("ok: Python ")


def test_cli_returns_1_when_the_translation_is_wrong(fake_cpp, files, capsys):
    (files / "prog.cpp").write_text("print(1)\nprint(2)\n")
    assert run_cli(files, "--translation", str(files / "prog.cpp")) == 1
    assert capsys.readouterr().out.strip() == "wrong_output: line 1: expected '16', got '1'"


def test_cli_compares_models_in_one_table(fake_cpp, files, capsys):
    replies = {"good": [fenced(PROGRAM, "cpp")], "bad": [fenced("print(0)", "cpp"), fenced("print(0)", "cpp")]}
    out = run_cli(files, "--model", "good", "--model", "bad", build=lambda spec: scripted(replies[spec]))
    captured = capsys.readouterr()
    rows = {line.split()[0]: line.split() for line in captured.out.splitlines()[2:]}
    assert out == 0 and rows["good"][1:3] == ["ok", "1"] and rows["bad"][1:3] == ["wrong_output", "2"]
    assert "good: ok: Python" in captured.err and "bad: wrong_output:" in captured.err


def test_cli_one_failing_model_does_not_lose_the_others(fake_cpp, files, capsys):
    clients = {"down": failing_client(), "up": scripted([fenced(PROGRAM, "cpp")])}
    assert run_cli(files, "--model", "down", "--model", "up", build=clients.__getitem__) == 0
    out = capsys.readouterr().out
    assert "error: could not reach the server" in out and " ok " in out


def test_cli_sends_repairs_and_temperature_to_the_model(fake_cpp, files):
    log = []
    run_cli(files, "--model", "m", "--repairs", "2", "--temperature", "0", build=lambda spec: scripted([fenced("print(1)", "cpp")] * 3, log))
    assert len(log) == 3 and all(payload["temperature"] == 0.0 for payload in log)


def test_cli_can_print_the_last_translation(fake_cpp, files, capsys):
    run_cli(files, "--model", "m", "--show-code", build=lambda spec: scripted([fenced(PROGRAM, "cpp")]))
    assert "--- m: last translation ---\n" + PROGRAM in capsys.readouterr().out


def test_cli_stdin_reaches_the_python_program(fake_cpp, files, capsys):
    (files / "in.txt").write_text("5 5\n")
    (files / "prog.cpp").write_text(PROGRAM)
    assert run_cli(files, "--translation", str(files / "prog.cpp")) == 0


def test_cli_needs_a_model_or_a_translation_but_not_both(fake_cpp, files):
    for extra in ([], ["--model", "m", "--translation", "x.cpp"]):
        with pytest.raises(SystemExit) as stop:
            run_cli(files, *extra)
        assert stop.value.code == 2


@pytest.mark.parametrize("extra", [["--model", "m", "--model", "m"], ["--model", "m", "--repeats", "0"],
                                   ["--model", "m", "--timeout", "0"], ["--model", "m", "--repairs", "-1"]])
def test_cli_rejects_a_model_listed_twice_and_bad_numbers(fake_cpp, files, extra):
    log = []
    with pytest.raises(SystemExit) as stop:
        run_cli(files, *extra, build=lambda spec: scripted([], log))
    assert stop.value.code == 2 and log == []


def test_cli_rejects_a_target_it_cannot_build(fake_cpp, files):
    with pytest.raises(SystemExit):
        run_cli(files, "--to", "cobol", "--model", "m")


def test_cli_reports_a_missing_program_without_a_traceback(fake_cpp, files, capsys):
    assert cli.main([str(files / "nope.py"), "--model", "m"], build=lambda spec: scripted([])) == 1
    assert capsys.readouterr().err.startswith("failed: ")


def test_cli_reports_a_python_program_that_fails(fake_cpp, files, capsys):
    (files / "prog.py").write_text("raise ValueError('bad input')")
    log = []
    assert run_cli(files, "--model", "m", build=lambda spec: scripted([fenced(PROGRAM, "cpp")], log)) == 1
    assert "the Python program failed" in capsys.readouterr().err and log == []


def test_cli_reports_an_unknown_provider_before_the_python_program_runs(fake_cpp, files, capsys):
    assert run_cli(files, "--model", "nosuchprovider:x") == 1
    assert "unknown provider 'nosuchprovider'" in capsys.readouterr().err


def test_cli_reports_a_missing_compiler(files, capsys, monkeypatch):
    real = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None if name in CPP.tools else real(name, *a, **k))
    (files / "prog.cpp").write_text("int main() {}")
    assert run_cli(files, "--translation", str(files / "prog.cpp")) == 1
    assert "failed: C++ needs one of g++" in capsys.readouterr().err


def test_build_client_reads_provider_and_model(monkeypatch):
    client = cli.build_client("ollama:qwen-test")
    assert (client.provider.name, client.model) == ("ollama", "qwen-test")
    monkeypatch.setenv("OLLAMA_MODEL", "from-env")
    assert cli.build_client("ollama").model == "from-env"


# ---------------------------------------------------------------- real compilers


CPP_SUM = """
#include <iostream>
int main() {
    long long total = 0, biggest = 0, x;
    while (std::cin >> x) { total += x; if (x > biggest) biggest = x; }
    std::cout << total << "\\n" << biggest << "\\n";
}
"""
RUST_SUM = """
use std::io::Read;
fn main() {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap();
    let nums: Vec<i64> = text.split_whitespace().map(|w| w.parse().unwrap()).collect();
    println!("{}\\n{}", nums.iter().sum::<i64>(), nums.iter().max().unwrap());
}
"""


@needs_gpp
def test_cpp_translation_builds_runs_and_matches(reference):
    report = evaluate(CPP_SUM, CPP, reference, STDIN, repeats=2)
    assert report.status == "ok" and report.native_seconds > 0 and report.compile_seconds > 0


@needs_gpp
def test_cpp_compile_error_message_comes_from_the_compiler(reference):
    report = evaluate("int main() { return 0 }\n", CPP, reference, STDIN, repeats=1)
    assert report.status == "compile_error" and "error" in report.detail and "main.cpp" in report.detail


@needs_gpp
def test_cpp_truncating_division_is_caught_as_wrong_output():
    ref = run_reference("print(sum((n - 50) // 7 for n in range(100)))", repeats=1)
    naive = "#include <iostream>\nint main() { long long t = 0; for (int n = 0; n < 100; ++n) t += (n - 50) / 7; std::cout << t << \"\\n\"; }"
    report = evaluate(naive, CPP, ref, repeats=1)
    assert report.status == "wrong_output" and report.detail.startswith("line 1: expected '-")


@needs_gpp
def test_cpp_infinite_loop_is_a_timeout(reference):
    report = evaluate("int main() { for (;;) {} }", CPP, reference, STDIN, repeats=1, timeout=1.0)
    assert report.status == "timeout"


@needs_gpp
def test_cpp_crash_is_a_runtime_error(reference):
    report = evaluate("#include <cstdlib>\nint main() { std::abort(); }", CPP, reference, STDIN, repeats=1)
    assert report.status == "runtime_error" and "signal 6" in report.detail


@needs_rustc
def test_rust_translation_builds_runs_and_matches(reference):
    report = evaluate(RUST_SUM, RUST, reference, STDIN, repeats=2)
    assert report.status == "ok" and report.native_seconds > 0


@needs_rustc
def test_rust_compile_error_and_panic(reference):
    assert evaluate("fn main() { let x: i32 = \"no\"; }", RUST, reference, STDIN, repeats=1).status == "compile_error"
    panic = evaluate("fn main() { let v: Vec<i32> = vec![]; println!(\"{}\", v[1]); }", RUST, reference, STDIN, repeats=1)
    assert panic.status == "runtime_error" and "exit code 101" in panic.detail and "index out of bounds" in panic.detail


@needs_gpp
def test_a_model_repairs_its_own_compile_error_end_to_end():
    log = []
    broken = CPP_SUM.replace("<< biggest << \"\\n\";", "<< biggest << \"\\n\"")  # a missing semicolon
    client = scripted([f"```cpp\n{broken}\n```", f"```cpp\n{CPP_SUM}\n```"], log)
    attempts = translate_and_check(client, PROGRAM, CPP, stdin=STDIN, repeats=1)
    assert [a.report.status for a in attempts] == ["compile_error", "ok"]
    assert "expected ';'" in log[1]["messages"][-1]["content"]


@needs_gpp
def test_cli_with_a_real_compiler(files, capsys):
    (files / "prog.cpp").write_text(CPP_SUM)
    assert run_cli(files, "--translation", str(files / "prog.cpp")) == 0
    assert capsys.readouterr().out.startswith("ok: Python ")


def test_sandbox_pins_the_locale_so_compiler_messages_stay_ascii(monkeypatch, tmp_path):
    from genai30.codegen.sandbox import _env
    monkeypatch.setenv("LANG", "C.UTF-8")
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
    env = _env(tmp_path)
    assert env["LC_ALL"] == "C" and "LANG" not in env
