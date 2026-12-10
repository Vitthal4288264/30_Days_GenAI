"""Day 14: the languages the harness can build and run.

A language is plain data: which tool builds it, the build command and how the result is started. Python is in the
table too, as the reference the translations are compared with. Adding a language is one more entry.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

Build = Callable[[str, Path, Path], list[str]]  # (tool, source file, output file) -> argv
Launch = Callable[[str, Path, Path], list[str]]  # (tool, source file, output file) -> argv that starts the program


@dataclass(frozen=True)
class Language:
    key: str
    name: str  # as written in prompts
    filename: str  # the source file inside the temporary directory
    tools: tuple[str, ...]  # executables that can build or run it; the first one found on PATH is used
    fences: tuple[str, ...]  # labels a reply may put after the opening ``` (the first is the one the prompt asks for)
    build: Build | None  # None for an interpreted language
    launch: Launch
    notes: str = ""  # language-specific advice, added to the prompt

    def tool(self) -> str | None:
        """Full path of the first tool that is installed, or None."""
        return next((path for name in self.tools if (path := shutil.which(name))), None)


PYTHON = Language(
    "python", "Python", "main.py", (sys.executable,), ("python", "py", "python3"),
    build=None,
    launch=lambda tool, src, out: [tool, "-I", str(src)],  # -I: ignore PYTHON* variables and the user's site-packages
)
CPP = Language(
    "cpp", "C++", "main.cpp", ("g++", "clang++", "c++"), ("cpp", "c++", "cc", "cxx"),
    build=lambda tool, src, out: [tool, "-O2", "-std=c++17", "-o", str(out), str(src)],
    launch=lambda tool, src, out: [str(out)],
    notes="One file, standard library only. It is compiled with `-O2 -std=c++17`.",
)
RUST = Language(
    "rust", "Rust", "main.rs", ("rustc",), ("rust", "rs"),
    build=lambda tool, src, out: [tool, "-O", "--edition", "2021", "-o", str(out), str(src)],
    launch=lambda tool, src, out: [str(out)],
    notes="One file with a `fn main`, standard library only, no crates. It is compiled with `rustc -O --edition 2021`.",
)

LANGUAGES: dict[str, Language] = {lang.key: lang for lang in (PYTHON, CPP, RUST)}
TARGETS = [key for key in LANGUAGES if key != "python"]  # what a program can be translated to
ALIASES = {"c++": "cpp", "cxx": "cpp", "rs": "rust", "py": "python"}


def get_language(name: str) -> Language:
    key = ALIASES.get(name.lower(), name.lower())
    if key not in LANGUAGES:
        raise ValueError(f"unknown language {name!r}, choose from {sorted(LANGUAGES)}")
    return LANGUAGES[key]
