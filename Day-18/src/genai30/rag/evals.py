"""Day 18: score retrieval against a golden set with recall@k, MRR@k and nDCG@k.

A golden case is a question plus the passages that answer it, quoted from the documents. A chunk is
relevant when it comes from that source and contains the passage, so the same golden set still works
after the chunk size or strategy changes. A case with no passages is a question the documents cannot
answer: it shows whether a score cutoff keeps such questions empty. Standard library only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Collection, Iterable, Sequence

from .core import Chunk
from .store import Hit

Retriever = Callable[[str], Sequence[Hit]]  # question -> hits, best first


@dataclass(frozen=True)
class Passage:
    source: str
    text: str
    grade: float = 1.0  # how much it matters to nDCG


@dataclass(frozen=True)
class Case:
    question: str
    relevant: tuple[Passage, ...] = ()  # empty: the documents cannot answer this


def recall_at_k(found: Sequence[Collection[int]], total: int, k: int) -> float:
    """Share of ``total`` passages covered by the first ``k`` ranks. ``found[i]`` is what rank i+1 covers."""
    if total < 1 or k < 1:
        raise ValueError("total and k must be at least 1")
    return len({number for rank in found[:k] for number in rank}) / total


def reciprocal_rank(gains: Sequence[float], k: int) -> float:
    """1 / rank of the first relevant result within ``k``, else 0. Its mean over questions is MRR."""
    return next((1 / rank for rank, gain in enumerate(gains[:k], 1) if gain > 0), 0.0)


def dcg(gains: Sequence[float]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))


def ndcg_at_k(gains: Sequence[float], ideal: Iterable[float], k: int) -> float:
    """DCG of the ranking over the DCG of the best ranking possible. ``ideal`` is every relevant gain."""
    best = dcg(sorted(ideal, reverse=True)[:k])
    return dcg(gains[:k]) / best if best else 0.0


def load_golden(path: str | Path) -> list[Case]:
    """One JSON object per line: {"question": ..., "relevant": [{"source": ..., "text": ..., "grade": 1}]}."""
    cases = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            question, relevant = row["question"], row["relevant"]  # required, so a typo is not "unanswerable"
            if not isinstance(relevant, list):
                raise ValueError("relevant must be a list")
            passages = tuple(Passage(p["source"], p["text"], p.get("grade", 1.0)) for p in relevant)
            strings = [question] + [value for p in passages for value in (p.source, p.text)]
            if not all(isinstance(value, str) and value.strip() for value in strings):
                raise ValueError("question, source and text must be non-empty strings")
            if not all(type(p.grade) in (int, float) and 0 < p.grade < math.inf for p in passages):
                raise ValueError("grade must be a number above 0")
        except (ValueError, KeyError, TypeError, AttributeError) as err:
            raise ValueError(f"{path}, line {number}: bad golden case: {err!r}") from err
        cases.append(Case(question, passages))
    return cases


@dataclass(frozen=True)
class CaseResult:
    question: str
    recall: float
    rr: float
    ndcg: float
    missed: tuple[str, ...] = ()  # passages that some chunk holds but the top k did not
    unreachable: tuple[str, ...] = ()  # passages no chunk holds: cut in two, or misquoted


@dataclass(frozen=True)
class Report:
    k: int
    results: tuple[CaseResult, ...]  # the answerable cases
    unanswerable: int = 0
    false_alarms: tuple[str, ...] = ()  # unanswerable questions that still got hits

    def mean(self, field: str) -> float:
        return sum(getattr(r, field) for r in self.results) / len(self.results)


def _flat(text: str) -> str:
    return " ".join(text.split()).casefold()


def _score(case: Case, hits: Sequence[Hit], chunks: Sequence[Chunk], k: int) -> CaseResult:
    def covers(chunk: Chunk) -> list[int]:
        wanted = [(i, p) for i, p in enumerate(case.relevant) if p.source == chunk.source]
        text = _flat(chunk.text) if wanted else ""
        return [i for i, p in wanted if _flat(p.text) in text]

    def gain(numbers: list[int]) -> float:
        return max((case.relevant[i].grade for i in numbers), default=0.0)

    holds = {chunk.id: covers(chunk) for chunk in chunks}
    found = [holds[hit.chunk.id] for hit in hits]
    gains = [gain(numbers) for numbers in found]
    reachable = {i for numbers in holds.values() for i in numbers}
    seen = {i for numbers in found for i in numbers}
    return CaseResult(
        case.question, recall_at_k(found, len(case.relevant), k), reciprocal_rank(gains, k),
        ndcg_at_k(gains, map(gain, holds.values()), k),
        tuple(p.text for i, p in enumerate(case.relevant) if i in reachable - seen),
        tuple(p.text for i, p in enumerate(case.relevant) if i not in reachable))


def evaluate(retrieve: Retriever, chunks: Iterable[Chunk], cases: Iterable[Case], k: int = 4) -> Report:
    """Run every case through ``retrieve``. ``chunks`` is everything that was indexed: nDCG needs it."""
    if k < 1:
        raise ValueError("k must be at least 1")
    chunks, cases = list(chunks), list(cases)
    known = {chunk.id: chunk for chunk in chunks}
    if len(known) != len(chunks):
        raise ValueError("two chunks share an id")
    if not any(case.relevant for case in cases):
        raise ValueError("the golden set needs at least one question with a relevant passage")
    sources = {chunk.source for chunk in chunks}
    strangers = sorted({p.source for case in cases for p in case.relevant} - sources)
    if strangers:
        raise ValueError(f"the golden set names sources that have no chunks: {strangers}")
    results, false_alarms, unanswerable = [], [], 0
    for case in cases:
        hits = list({hit.chunk.id: hit for hit in retrieve(case.question)}.values())  # a repeat counts once
        if any(known.get(hit.chunk.id) != hit.chunk for hit in hits):
            raise ValueError("the retriever returned a chunk that is not in `chunks`")
        if case.relevant:
            results.append(_score(case, hits[:k], chunks, k))
        else:
            unanswerable += 1
            false_alarms += [case.question] if hits else []
    return Report(k, tuple(results), unanswerable, tuple(false_alarms))


def sweep_cutoffs(search: Retriever, chunks: Iterable[Chunk], cases: Iterable[Case], cutoffs: Iterable[float],
                  k: int = 4) -> list[tuple[float, Report]]:
    """The report for each ``min_score``. Every question is searched once, then filtered per cutoff."""
    chunks, cases = list(chunks), list(cases)
    memo = {case.question: list(search(case.question)) for case in cases}
    return [(cutoff, evaluate(lambda q: [h for h in memo[q] if h.score >= cutoff], chunks, cases, k))
            for cutoff in cutoffs]


def _alarms(report: Report) -> str:
    return f"{len(report.false_alarms)}/{report.unanswerable}" if report.unanswerable else "n/a"


def format_report(report: Report) -> str:
    k = report.k
    lines = [f"recall@{k} {report.mean('recall'):.2f}  MRR@{k} {report.mean('rr'):.2f}  "
             f"nDCG@{k} {report.mean('ndcg'):.2f}  false alarms {_alarms(report)}",
             "recall    rr  nDCG  question"]
    for r in report.results:
        lines.append(f"{r.recall:6.2f}{r.rr:6.2f}{r.ndcg:6.2f}  {r.question}")
        lines += [f"{'':20}missed: {text}" for text in r.missed]
        lines += [f"{'':20}in no chunk: {text}" for text in r.unreachable]
    lines += [f"false alarm: {question}" for question in report.false_alarms]
    return "\n".join(lines)


def format_sweep(rows: Sequence[tuple[float, Report]]) -> str:
    lines = ["min_score  recall   MRR  nDCG  false alarms"]
    lines += [f"{cutoff:9.2f}{report.mean('recall'):8.2f}{report.mean('rr'):6.2f}{report.mean('ndcg'):6.2f}  "
              f"{_alarms(report):>12}" for cutoff, report in rows]
    return "\n".join(lines)
