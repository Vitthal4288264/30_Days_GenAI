"""Day 14: build and run a program in a throwaway directory, with a timeout.

Generated code is never run in this process or in the caller's directory. Each build and each run is a subprocess in
a fresh temporary directory that is deleted afterwards, with a time limit, a stripped environment (no API keys),
output and memory caps (POSIX only) and the whole process group killed when it ends.

This is a guard rail against mistakes, not a security boundary: the program can still read any file the user can
and use the network. Run untrusted code inside a container or a virtual machine.
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .languages import Language

try:
    import resource  # POSIX only
except ImportError:  # pragma: no cover
    resource = None

BUILD_FILE_MB = 256  # the largest file a build may write
RUN_FILE_MB = 16  # the largest file a run may write; stops a runaway print loop
KEEP_ENV = ("PATH", "LD_LIBRARY_PATH", "SYSTEMROOT", "RUSTUP_TOOLCHAIN")


class ToolMissing(RuntimeError):
    """The compiler or interpreter for a language is not installed. A setup problem, not a bad translation."""


@dataclass(frozen=True)
class Outcome:
    returncode: int | None  # None when the timeout killed it; negative when a signal did
    stdout: str
    stderr: str
    seconds: float
    timed_out: bool = False
    truncated: bool = False  # stdout or stderr was longer than max_output

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


@dataclass(frozen=True)
class Execution:
    build: Outcome | None  # None for an interpreted language
    runs: tuple[Outcome, ...]  # one per repeat; empty when the build failed

    @property
    def final(self) -> Outcome:
        """The outcome that decides the status: the failed build, otherwise the last run."""
        return self.build if self.build is not None and not self.build.ok else self.runs[-1]

    @property
    def status(self) -> str:
        if self.final is self.build:
            return "compile_error"
        return "timeout" if self.final.timed_out else ("ok" if self.final.ok else "runtime_error")

    @property
    def seconds(self) -> float | None:
        """The fastest run (the least disturbed by the rest of the machine), or None unless every run succeeded."""
        return min(run.seconds for run in self.runs) if self.status == "ok" else None


def _env(root: Path) -> dict[str, str]:
    env = {key: os.environ[key] for key in KEEP_ENV if key in os.environ}
    # LC_ALL=C keeps compiler messages plain ASCII and identical on every machine: a UTF-8 locale makes g++
    # print curly quotes (expected ‘;’). Python children still get UTF-8 I/O (PEP 538/540).
    env.update(HOME=str(root), TMPDIR=str(root), LC_ALL="C")
    for name, default in (("RUSTUP_HOME", ".rustup"), ("CARGO_HOME", ".cargo")):  # rustc finds its toolchain here
        path = os.environ.get(name) or str(Path.home() / default)
        if Path(path).is_dir():
            env[name] = path
    return env


def _limits(memory_mb: int | None, file_mb: int):
    if resource is None:  # pragma: no cover
        return None

    def apply() -> None:  # runs in the child, just before the program starts
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_mb << 20, file_mb << 20))
        if memory_mb:
            resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))

    return apply


def _read(path: Path, limit: int) -> tuple[str, bool]:
    with open(path, "rb") as handle:
        data = handle.read(limit + 1)
    return data[:limit].decode("utf-8", errors="replace"), len(data) > limit


def _run(argv: list[str], root: Path, timeout: float, memory_mb: int | None, file_mb: int, max_output: int) -> Outcome:
    # Output goes to files, not pipes: a program that prints forever fills a capped file, not this process's memory.
    posix = os.name == "posix"
    with open(root / "stdin", "rb") as stdin, open(root / "out", "wb") as out, open(root / "err", "wb") as err:
        start = time.perf_counter()
        try:
            proc = subprocess.Popen(argv, cwd=root / "work", stdin=stdin, stdout=out, stderr=err, env=_env(root),
                                    start_new_session=posix, preexec_fn=_limits(memory_mb, file_mb) if posix else None)
        except OSError as problem:
            return Outcome(127, "", f"could not start {argv[0]}: {problem}", 0.0)
        timed_out = False
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            try:  # also after a normal exit, so a program cannot leave something running behind it
                os.killpg(proc.pid, signal.SIGKILL) if posix else proc.kill()
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
        seconds = time.perf_counter() - start
    stdout, cut_out = _read(root / "out", max_output)
    stderr, cut_err = _read(root / "err", max_output)
    return Outcome(None if timed_out else proc.returncode, stdout, stderr, seconds, timed_out, cut_out or cut_err)


def require(language: Language) -> str:
    """The tool that builds or runs ``language``; raises ToolMissing when it is not installed."""
    tool = language.tool()
    if tool is None:
        raise ToolMissing(f"{language.name} needs one of {', '.join(language.tools)} on PATH, and none was found")
    return tool


def build_and_run(language: Language, source: str, stdin: str = "", *, repeats: int = 1, build_timeout: float = 60.0,
                  run_timeout: float = 10.0, memory_mb: int | None = 1024, max_output: int = 1_000_000) -> Execution:
    """Build ``source`` once, then run it ``repeats`` times (stopping at the first failure). Raises ToolMissing."""
    tool = require(language)
    with tempfile.TemporaryDirectory(prefix="genai30-") as tmp:
        root = Path(tmp)
        (root / "work").mkdir()
        source_file, program = root / "work" / language.filename, root / "work" / "program"
        source_file.write_text(source, encoding="utf-8")
        (root / "stdin").write_text(stdin, encoding="utf-8")
        build = None
        if language.build is not None:
            build = _run(language.build(tool, source_file, program), root, build_timeout, None, BUILD_FILE_MB, max_output)
            if not build.ok:
                return Execution(build, ())
        runs: list[Outcome] = []
        for _ in range(max(1, repeats)):
            runs.append(_run(language.launch(tool, source_file, program), root, run_timeout, memory_mb, RUN_FILE_MB, max_output))
            if not runs[-1].ok:
                break
        return Execution(build, tuple(runs))
