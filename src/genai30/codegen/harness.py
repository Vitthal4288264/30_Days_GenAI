"""Day 14: the translate, build, run, compare loop.

The Python program runs first, once, and its output is the answer key. Each translation is then built and run in the
sandbox on the same input and compared with it. A translation that fails is sent back to the model with the reason
(the compiler's message, the crash, or the first line of output that differs) for up to ``repairs`` more tries.
A failed model call (``LLMError``) is not caught here: it says nothing about how well the model translates.
"""

from __future__ import annotations

from dataclasses import dataclass

from genai30.llm.client import ChatClient

from .languages import PYTHON, Language
from .report import Report, first_difference
from .sandbox import Execution, build_and_run, require
from .translate import Translation, build_messages, translate


class ReferenceFailed(RuntimeError):
    """The Python program itself does not run (or prints too much), so there is nothing to compare with."""


@dataclass(frozen=True)
class Attempt:
    translation: Translation
    report: Report


def _tail(text: str, lines: int = 12, width: int = 1500) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])[-width:]


def run_reference(source: str, stdin: str = "", *, repeats: int = 3, timeout: float = 20.0) -> Execution:
    """Run the Python program; its stdout is what every translation has to print."""
    reference = build_and_run(PYTHON, source, stdin, repeats=repeats, run_timeout=timeout)
    if reference.status != "ok":
        failed = reference.final
        why = f"timed out after {timeout:g}s" if failed.timed_out else f"exit code {failed.returncode}: {_tail(failed.stderr)}"
        raise ReferenceFailed(f"the Python program failed ({why})")
    if reference.final.truncated:
        raise ReferenceFailed("the Python program prints more than the harness compares (1 MB)")
    return reference


def evaluate(code: str, language: Language, reference: Execution, stdin: str = "", *, repeats: int = 3,
             timeout: float = 20.0, rel_tol: float = 0.0, build_timeout: float = 60.0) -> Report:
    """Build and run ``code`` and compare its output with the reference run."""
    run = build_and_run(language, code, stdin, repeats=repeats, build_timeout=build_timeout, run_timeout=timeout)
    last = run.final
    if run.status == "compile_error":
        return Report("compile_error", "timed out" if last.timed_out else _tail(last.stderr))
    if run.status == "timeout":
        return Report("timeout", f"still running after {timeout:g}s")
    if run.status == "runtime_error":
        how = f"killed by signal {-last.returncode}" if last.returncode < 0 else f"exit code {last.returncode}"
        return Report("runtime_error", how + (f": {_tail(last.stderr)}" if last.stderr.strip() else ""))
    difference = "the output is longer than the harness compares (1 MB)" if last.truncated else \
        first_difference(reference.final.stdout, last.stdout, rel_tol)
    if difference:
        return Report("wrong_output", difference)
    return Report("ok", python_seconds=reference.seconds, native_seconds=run.seconds,
                  compile_seconds=run.build.seconds if run.build else None)


def feedback(report: Report, language: Language) -> str:
    """The message that goes back to the model after a failed attempt."""
    reason = {
        "no_code": f"I could not use your reply: {report.detail}.",
        "compile_error": f"It does not compile:\n{report.detail}",
        "runtime_error": f"It fails when run: {report.detail}",
        "timeout": f"It is too slow: {report.detail}.",
        "wrong_output": f"Its output is not the Python program's output. First difference: {report.detail}",
    }[report.status]
    return f"{reason}\nReply with the complete corrected {language.name} program in one `{language.fences[0]}` block."


def translate_and_check(client: ChatClient, source: str, language: Language, *, reference: Execution | None = None,
                        stdin: str = "", repairs: int = 1, repeats: int = 3, timeout: float = 20.0,
                        rel_tol: float = 0.0, build_timeout: float = 60.0, **options: object) -> list[Attempt]:
    """Ask for a translation, check it, and on failure ask again with the reason, ``repairs`` times at most.

    Returns every attempt, the last one being the result. Pass ``reference`` to reuse one run of the Python program
    for several models. ``options`` (for example temperature) go to every request.
    """
    require(language)  # a missing compiler and a broken Python program are both found before any model call
    reference = reference or run_reference(source, stdin, repeats=repeats, timeout=timeout)
    messages = build_messages(source, language)
    attempts: list[Attempt] = []
    for _ in range(repairs + 1):
        translation = translate(client, messages, language, **options)
        report = (evaluate(translation.code, language, reference, stdin, repeats=repeats, timeout=timeout,
                           rel_tol=rel_tol, build_timeout=build_timeout)
                  if translation.code else Report("no_code", translation.error))
        attempts.append(Attempt(translation, report))
        if report.status == "ok":
            break
        messages += [{"role": "assistant", "content": translation.reply},
                     {"role": "user", "content": feedback(report, language)}]
    return attempts
