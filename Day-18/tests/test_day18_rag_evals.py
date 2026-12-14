import json
import math

import pytest

from genai30.rag import (Case, Chunk, Document, Hit, Passage, RagChat, VectorStore, chunk_document, evaluate,
                         format_report, format_sweep, hash_embedder, load_golden, ndcg_at_k, recall_at_k,
                         reciprocal_rank, sweep_cutoffs)
from genai30.rag.evals import dcg


def chunk(text, index=0, source="a.md"):
    return Chunk(text, source, index, 0, len(text))


CHUNKS = [chunk("Refunds take five working days.", 0), chunk("Invoices go out monthly.", 1),
          chunk("Cancel any time from settings.", 2), chunk("Install with pip.", 0, "b.md")]
REFUND = Passage("a.md", "five working days")
CANCEL = Passage("a.md", "cancel any time")


def returns(*chunks, score=0.5):
    return lambda question: [Hit(c, score) for c in chunks]


# --- the three metrics ---

def test_recall_counts_passages_covered_in_the_first_k_ranks():
    found = [[0], [], [1]]
    assert recall_at_k(found, 2, 1) == 0.5
    assert recall_at_k(found, 2, 2) == 0.5
    assert recall_at_k(found, 2, 3) == 1.0


def test_recall_does_not_count_a_passage_twice():
    assert recall_at_k([[0], [0], [0]], 2, 3) == 0.5


@pytest.mark.parametrize("total, k", [(0, 1), (1, 0)])
def test_recall_rejects_nonsense(total, k):
    with pytest.raises(ValueError):
        recall_at_k([[0]], total, k)


def test_reciprocal_rank_uses_the_first_relevant_result():
    assert reciprocal_rank([0, 0, 1, 1], 4) == pytest.approx(1 / 3)
    assert reciprocal_rank([1, 0], 4) == 1.0
    assert reciprocal_rank([0, 0, 1], 2) == 0.0
    assert reciprocal_rank([], 4) == 0.0


def test_ndcg_matches_the_textbook_example():
    # the worked example with graded relevance 3, 2, 3, 0, 1, 2 and two unretrieved documents graded 3 and 2
    ranked, judged = [3, 2, 3, 0, 1, 2], [3, 2, 3, 0, 1, 2, 3, 2]
    assert dcg(ranked) == pytest.approx(6.861, abs=0.001)
    assert ndcg_at_k(ranked, judged, 6) == pytest.approx(0.785, abs=0.001)


def test_ndcg_is_one_for_the_best_order_and_lower_for_a_worse_one():
    assert ndcg_at_k([2, 1, 0], [1, 2, 0], 3) == 1.0
    assert ndcg_at_k([0, 1], [1], 2) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k([0, 0], [1], 2) == 0.0
    assert ndcg_at_k([0], [0], 1) == 0.0


# --- evaluate ---

def test_a_case_is_scored_by_hand():
    report = evaluate(returns(CHUNKS[1], CHUNKS[0]), CHUNKS, [Case("q", (REFUND, CANCEL))], k=2)
    [result] = report.results
    assert result.recall == 0.5
    assert result.rr == 0.5
    assert result.ndcg == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert result.missed == ("cancel any time",)
    assert result.unreachable == ()


def test_means_are_over_the_answerable_questions_only():
    cases = [Case("one", (REFUND,)), Case("two", (CANCEL,)), Case("off topic")]
    report = evaluate(returns(CHUNKS[0]), CHUNKS, cases, k=1)
    assert [report.mean(name) for name in ("recall", "rr", "ndcg")] == [0.5, 0.5, 0.5]
    assert report.unanswerable == 1
    assert report.false_alarms == ("off topic",)


def test_an_empty_result_for_an_unanswerable_question_is_not_a_false_alarm():
    report = evaluate(lambda q: [], CHUNKS, [Case("one", (REFUND,)), Case("off topic")])
    assert report.false_alarms == ()
    assert report.mean("recall") == 0.0


def test_matching_ignores_case_and_line_breaks():
    chunks = [chunk("Refunds take\nFive   working days.")]
    report = evaluate(returns(*chunks), chunks, [Case("q", (Passage("a.md", "five working\ndays"),))])
    assert report.mean("recall") == 1.0


def test_the_passage_must_come_from_the_named_source():
    report = evaluate(returns(CHUNKS[0]), CHUNKS, [Case("q", (Passage("b.md", "five working days"),))])
    assert report.mean("recall") == 0.0
    assert report.results[0].unreachable == ("five working days",)


def test_a_passage_cut_by_the_chunker_is_reported_and_counts_as_a_miss():
    chunks = [chunk("Refunds take five", 0), chunk("working days.", 1)]
    report = evaluate(returns(*chunks), chunks, [Case("q", (REFUND,))])
    assert report.mean("recall") == 0.0
    assert report.results[0].unreachable == ("five working days",)
    assert report.results[0].missed == ()


def test_a_grade_changes_ndcg_but_not_recall():
    cases = [Case("q", (Passage("a.md", "five working days", 1), Passage("a.md", "cancel any time", 3)))]
    weak_first = evaluate(returns(CHUNKS[0], CHUNKS[2]), CHUNKS, cases, k=2)
    strong_first = evaluate(returns(CHUNKS[2], CHUNKS[0]), CHUNKS, cases, k=2)
    assert weak_first.mean("recall") == strong_first.mean("recall") == 1.0
    assert strong_first.mean("ndcg") == 1.0
    assert weak_first.mean("ndcg") == pytest.approx((1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3)))


def test_one_chunk_holding_two_passages_covers_both():
    chunks = [chunk("Refunds take five working days. Cancel any time.")]
    report = evaluate(returns(*chunks), chunks, [Case("q", (REFUND, CANCEL))])
    assert (report.mean("recall"), report.mean("ndcg")) == (1.0, 1.0)


def test_overlapping_chunks_count_once_for_recall_but_each_is_relevant_to_ndcg():
    chunks = [chunk("five working days", 0), chunk("in five working days", 1)]
    report = evaluate(returns(chunks[0]), chunks, [Case("q", (REFUND,))], k=2)
    assert report.mean("recall") == 1.0
    assert report.mean("ndcg") == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_a_chunk_returned_twice_cannot_push_ndcg_above_one():
    report = evaluate(returns(CHUNKS[0], CHUNKS[0], CHUNKS[1]), CHUNKS, [Case("q", (REFUND,))], k=3)
    assert report.mean("ndcg") == 1.0


def test_only_the_first_k_hits_are_scored():
    report = evaluate(returns(CHUNKS[1], CHUNKS[2], CHUNKS[0]), CHUNKS, [Case("q", (REFUND,))], k=2)
    assert (report.mean("recall"), report.mean("rr"), report.mean("ndcg")) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("chunks, cases, k, message", [
    (CHUNKS, [Case("q", (REFUND,))], 0, "k must be"),
    (CHUNKS, [], 4, "at least one question"),
    (CHUNKS, [Case("off topic")], 4, "at least one question"),
    (CHUNKS + [CHUNKS[0]], [Case("q", (REFUND,))], 4, "share an id"),
    (CHUNKS, [Case("q", (Passage("typo.md", "x"),))], 4, "typo.md"),
])
def test_evaluate_refuses_input_that_would_give_a_misleading_number(chunks, cases, k, message):
    with pytest.raises(ValueError, match=message):
        evaluate(returns(), chunks, cases, k)


@pytest.mark.parametrize("stranger", [chunk("new", 9), chunk("edited text", 0)])
def test_hits_must_come_from_the_given_chunks(stranger):
    with pytest.raises(ValueError, match="not in `chunks`"):
        evaluate(returns(stranger), CHUNKS, [Case("q", (REFUND,))])


# --- the golden file ---

def write(tmp_path, *rows, encoding="utf-8"):
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows), encoding=encoding)
    return path


def test_load_golden(tmp_path):
    path = write(tmp_path, {"question": "q", "relevant": [{"source": "a.md", "text": "t"}]}, "",
                 {"question": "off topic", "relevant": []},
                 {"question": "r", "relevant": [{"source": "a.md", "text": "u", "grade": 2}]})
    assert load_golden(path) == [Case("q", (Passage("a.md", "t"),)), Case("off topic"),
                                 Case("r", (Passage("a.md", "u", 2),))]


def test_load_golden_accepts_a_byte_order_mark(tmp_path):
    path = write(tmp_path, {"question": "q", "relevant": []}, encoding="utf-8-sig")
    assert load_golden(path) == [Case("q")]


@pytest.mark.parametrize("bad", [
    "not json", "[1]", {"question": "q"}, {"relevant": []}, {"question": " ", "relevant": []},
    {"question": "q", "relevant": ""}, {"question": "q", "relevant": {}}, {"question": "q", "relevant": ["a.md"]},
    {"question": "q", "relevant": [{"source": "a.md"}]},
    {"question": "q", "relevant": [{"source": "a.md", "text": "  "}]},
    {"question": "q", "relevant": [{"source": "a.md", "text": "t", "grade": 0}]},
    {"question": "q", "relevant": [{"source": "a.md", "text": "t", "grade": "2"}]},
    {"question": "q", "relevant": [{"source": "a.md", "text": "t", "grade": True}]},
    '{"question": "q", "relevant": [{"source": "a.md", "text": "t", "grade": NaN}]}',
])
def test_load_golden_names_the_bad_line(tmp_path, bad):
    path = write(tmp_path, {"question": "fine", "relevant": []}, bad)
    with pytest.raises(ValueError, match="line 2: bad golden case"):
        load_golden(path)


# --- cutoffs and reports ---

def test_a_higher_cutoff_trades_false_alarms_for_recall():
    scores = {"refund": [Hit(CHUNKS[0], 0.6)], "cancel": [Hit(CHUNKS[2], 0.3)], "weather": [Hit(CHUNKS[1], 0.4)]}
    cases = [Case("refund", (REFUND,)), Case("cancel", (CANCEL,)), Case("weather")]
    rows = sweep_cutoffs(scores.__getitem__, CHUNKS, cases, [0.0, 0.4, 0.5, 0.9])
    assert [cutoff for cutoff, _ in rows] == [0.0, 0.4, 0.5, 0.9]
    assert [r.mean("recall") for _, r in rows] == [1.0, 0.5, 0.5, 0.0]
    assert [len(r.false_alarms) for _, r in rows] == [1, 1, 0, 0]  # a score equal to the cutoff is kept


def test_the_sweep_searches_each_question_once():
    asked = []

    def search(question):
        asked.append(question)
        return [Hit(CHUNKS[0], 0.5)]

    sweep_cutoffs(search, CHUNKS, [Case("one", (REFUND,)), Case("two")], [0.0, 0.1, 0.2])
    assert asked == ["one", "two"]


def test_reports_show_misses_and_false_alarms():
    cases = [Case("how long?", (REFUND,)), Case("cut?", (Passage("a.md", "not there"),)), Case("weather?")]
    text = format_report(evaluate(returns(CHUNKS[1]), CHUNKS, cases, k=1))
    assert "recall@1 0.00  MRR@1 0.00  nDCG@1 0.00  false alarms 1/1" in text
    assert "missed: five working days" in text
    assert "in no chunk: not there" in text
    assert "false alarm: weather?" in text


def test_reports_without_unanswerable_questions_say_na():
    rows = sweep_cutoffs(returns(CHUNKS[0]), CHUNKS, [Case("q", (REFUND,))], [0.25])
    assert format_report(rows[0][1]).splitlines()[0].endswith("false alarms n/a")
    assert format_sweep(rows).splitlines()[1].split() == ["0.25", "1.00", "1.00", "1.00", "n/a"]


# --- with the real store and chat ---

DOC = Document("# Billing\n\n## Refunds\n\nA refund takes five working days.\n\n"
               "## Invoices\n\nAn invoice is sent by email each month.", "billing.md")
GOLDEN = [Case("how long does a refund take", (Passage("billing.md", "five working days"),)),
          Case("when is the invoice sent", (Passage("billing.md", "sent by email each month"),))]


@pytest.mark.parametrize("strategy, size", [("heading", 300), ("recursive", 60), ("fixed", 400)])
def test_the_same_golden_set_works_across_chunkings(strategy, size):
    chunks = chunk_document(DOC, strategy, size=size, overlap=0)
    store = VectorStore(hash_embedder())
    store.index(chunks)
    report = evaluate(lambda q: store.search(q, 4), chunks, GOLDEN)
    assert report.mean("recall") == 1.0
    assert 0 < report.mean("ndcg") <= 1.0


def test_rag_chat_retrieval_can_be_evaluated_with_its_cutoff():
    chunks = chunk_document(DOC, "heading", size=300, overlap=0)
    store = VectorStore(hash_embedder())
    store.index(chunks)
    strict = RagChat(store, client=None, min_score=0.99)
    report = evaluate(strict.retrieve, chunks, GOLDEN + [Case("what is the weather in Oslo")])
    assert report.mean("recall") == 0.0
    assert report.false_alarms == ()


def test_a_zero_score_tie_can_look_like_a_find_unless_the_retriever_drops_it():
    chunks = [chunk("Refunds take five working days.")]
    store = VectorStore(hash_embedder())
    store.index(chunks)
    cases = [Case("zebra", (REFUND,))]  # shares no word with the chunk, so the chunk scores 0
    assert evaluate(store.search, chunks, cases).mean("recall") == 1.0
    assert evaluate(lambda q: [h for h in store.search(q) if h.score > 0], chunks, cases).mean("recall") == 0.0
