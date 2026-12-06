import contextlib
import io
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from genai30.hf import (
    Answer,
    Entity,
    ExtractiveQA,
    HFError,
    Sentiment,
    analyze_sentiment,
    answer_question,
    best_span,
    find_entities,
    load,
    main,
    model_name,
)

SRC = Path(__file__).resolve().parents[1] / "src"
TEXT = "Ada Lovelace wrote the first program in London ."


def run_python(*args):
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    return subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True, timeout=60)


def fake_sentiment(texts, **options):
    return [{"label": "POSITIVE" if "good" in t else "NEGATIVE", "score": 0.9} for t in texts]


def fake_ner(text):
    return [
        {"entity_group": "PER", "word": "ada lovelace", "score": 0.99, "start": 0, "end": 12},
        {"entity_group": "LOC", "word": "london", "score": 0.40, "start": 39, "end": 46},
    ]


def fake_qa(question, context):
    return {"answer": "London", "score": 0.8, "start": context.index("London"), "end": context.index("London") + 6}


def loader_for(runner):
    calls = []

    def loader(task, model):
        calls.append((task, model))
        return runner

    loader.calls = calls
    return loader


def no_loading(task, model):
    raise AssertionError("a model must not be loaded for unusable input")


@pytest.fixture
def clean_env(monkeypatch):
    for task in ("SENTIMENT", "NER", "QA"):
        monkeypatch.delenv(f"HF_{task}_MODEL", raising=False)
    return monkeypatch


# --- lazy imports -----------------------------------------------------------------------------------------------


def test_importing_the_package_loads_no_heavy_library():
    done = run_python("-c", "import sys, genai30.hf; print([m for m in ('torch', 'transformers') if m in sys.modules])")
    assert done.stdout.strip() == "[]", done.stderr


def test_command_line_help_works_as_a_module():
    done = run_python("-m", "genai30.hf", "--help")
    assert done.returncode == 0, done.stderr
    assert all(task in done.stdout for task in ("sentiment", "ner", "qa"))


# --- model names and loading ------------------------------------------------------------------------------------


def test_model_name_prefers_the_argument_then_the_environment(clean_env):
    assert model_name("ner") is None
    clean_env.setenv("HF_NER_MODEL", "from-env")
    assert model_name("ner") == "from-env"
    assert model_name("ner", "from-arg") == "from-arg"
    assert model_name("sentiment") is None


def test_load_rejects_an_unknown_task():
    with pytest.raises(HFError, match="unknown task"):
        load("poetry")


def test_question_answering_needs_a_model_name(clean_env):
    with pytest.raises(HFError, match="HF_QA_MODEL"):
        load("qa")


def test_missing_libraries_give_an_install_hint(clean_env):
    clean_env.setitem(sys.modules, "torch", None)  # makes `import torch` raise ImportError
    with pytest.raises(HFError, match=r"pip install -e \.\[hf\]"):
        load("sentiment")


def fake_libraries(monkeypatch, pipeline):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(no_grad=contextlib.nullcontext))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=pipeline))


def test_load_passes_the_task_model_and_aggregation(clean_env):
    seen = []
    fake_libraries(clean_env, lambda task, **kwargs: seen.append((task, kwargs)) or "runner")
    assert load("sentiment") == "runner"
    clean_env.setenv("HF_NER_MODEL", "my/ner")
    load("ner")
    assert seen == [
        ("sentiment-analysis", {"model": None}),
        ("token-classification", {"model": "my/ner", "aggregation_strategy": "first"}),
    ]


def test_a_model_that_cannot_be_loaded_is_reported(clean_env):
    def pipeline(task, **kwargs):
        raise OSError("not found")

    fake_libraries(clean_env, pipeline)
    with pytest.raises(HFError, match="could not load the sentiment model nope: not found"):
        load("sentiment", "nope")


# --- sentiment and entities -------------------------------------------------------------------------------------


def test_sentiment_skips_blank_lines_and_asks_for_truncation():
    seen = []

    def pipe(texts, **options):
        seen.append((texts, options))
        return fake_sentiment(texts)

    results = analyze_sentiment(pipe, ["good day", "   ", "bad day"])
    assert results == [Sentiment("good day", "POSITIVE", 0.9), Sentiment("bad day", "NEGATIVE", 0.9)]
    assert seen == [(["good day", "bad day"], {"truncation": True})]


@pytest.mark.parametrize("texts", [[], [""], ["  ", "\n"]])
def test_sentiment_needs_some_text(texts):
    with pytest.raises(HFError, match="empty"):
        analyze_sentiment(fake_sentiment, texts)


def test_entities_are_quoted_from_the_original_text():
    assert find_entities(fake_ner, TEXT)[0] == Entity("PER", "Ada Lovelace", 0.99, 0, 12)


def test_entity_offsets_move_past_surrounding_spaces():
    london = find_entities(fake_ner, TEXT)[1]  # the fake offsets 39-46 start on a space
    assert (london.text, london.start, london.end) == ("London", 40, 46)
    assert TEXT[london.start : london.end] == london.text


def test_entities_below_the_minimum_score_are_dropped():
    assert [e.label for e in find_entities(fake_ner, TEXT, min_score=0.5)] == ["PER"]


def test_entities_without_offsets_or_groups_still_work():
    raw = [{"entity": "B-LOC", "word": "london", "score": 1, "start": None, "end": None}]
    assert find_entities(lambda text: raw, TEXT) == [Entity("B-LOC", "london", 1.0)]


def test_entities_need_some_text():
    with pytest.raises(HFError):
        find_entities(fake_ner, "  ")


# --- choosing an answer span ------------------------------------------------------------------------------------


def test_best_span_picks_the_highest_start_and_end():
    start, end, logit, probability = best_span([0, 5, 0, 0], [0, 0, 4, 0], [True] * 4)
    assert (start, end, logit) == (1, 2, 9)
    assert 0 < probability <= 1


def test_best_span_never_ends_before_it_starts():
    start, end, _, _ = best_span([0, 0, 9], [9, 0, 1], [True] * 3)
    assert start <= end


def test_best_span_limits_the_answer_length():
    assert best_span([9, 0, 0, 0], [0, 1, 0, 9], [True] * 4, max_tokens=2)[:2] == (0, 1)


def test_best_span_ignores_positions_outside_the_context():
    assert best_span([50, 1, 2], [50, 1, 2], [False, True, True])[:2] == (2, 2)


def test_best_span_probability_is_the_product_of_two_softmaxes():
    probability = best_span([99, math.log(3), 0], [99, math.log(3), 0], [False, True, True])[3]
    assert probability == pytest.approx(0.75 * 0.75)


def test_best_span_copes_with_large_logits():
    assert best_span([1000, 0], [1000, 0], [True, True])[3] == pytest.approx(1.0)


@pytest.mark.parametrize("allowed, max_tokens", [([False, False], 5), ([True, True], 0)])
def test_best_span_needs_a_candidate(allowed, max_tokens):
    with pytest.raises(HFError):
        best_span([1, 1], [1, 1], allowed, max_tokens)


# --- the question answering runner, with a fake tokenizer and model ---------------------------------------------


class Rows:
    def __init__(self, rows):
        self.rows = rows

    def tolist(self):
        return self.rows


class Batch(dict):
    def sequence_ids(self, window):
        return [None, 0, None, 1, 1, None]  # [CLS] question [SEP] context context [SEP]


class FakeTokenizer:
    is_fast, model_max_length = True, 64

    def __init__(self):
        self.calls = []

    def __call__(self, question, context=None, **options):
        if context is None:
            return {"input_ids": question.split()}
        self.calls.append(options)
        windows = [[(0, 0), (0, 1), (0, 0), (0, 3), (3, 7), (0, 0)], [(0, 0), (0, 1), (0, 0), (7, 11), (11, 16), (0, 0)]]
        return Batch(offset_mapping=Rows(windows), overflow_to_sample_mapping=Rows([0, 0]))

    def num_special_tokens_to_add(self, pair):
        return 3


def fake_model(**inputs):
    assert not inputs  # offsets and the window map must not reach the model
    flat, peak = [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 8, 0]
    return types.SimpleNamespace(start_logits=Rows([flat, peak]), end_logits=Rows([flat, peak]))


def test_the_answer_comes_from_the_best_window(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(no_grad=contextlib.nullcontext))
    context = "in old town hall"
    result = ExtractiveQA(FakeTokenizer(), fake_model)("where?", context)
    assert (result["answer"], result["start"], result["end"]) == ("hall", 12, 16)
    assert context[result["start"] : result["end"]] == "hall"
    assert result["score"] > 0.99


def test_window_size_and_stride_fit_the_model(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(no_grad=contextlib.nullcontext))
    tokenizer = FakeTokenizer()
    ExtractiveQA(tokenizer, fake_model)("q " * 41, "in old town hall")
    options = tokenizer.calls[0]
    assert (options["max_length"], options["stride"]) == (64, 10)  # 64 - 41 - 3 = 20 tokens of room


def test_a_question_that_fills_the_window_is_refused(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(no_grad=contextlib.nullcontext))
    with pytest.raises(HFError, match="too long"):
        ExtractiveQA(FakeTokenizer(), fake_model)("q " * 60, "context")


def test_a_slow_tokenizer_is_refused():
    with pytest.raises(HFError, match="fast tokenizer"):
        ExtractiveQA(types.SimpleNamespace(is_fast=False), fake_model)


def test_answer_question_returns_the_quoted_answer():
    assert answer_question(fake_qa, "Where?", TEXT) == Answer("London", 0.8, 40, 46)


def test_a_weak_or_empty_answer_is_none():
    assert answer_question(fake_qa, "Where?", TEXT, min_score=0.9) is None
    assert answer_question(lambda **kw: {"answer": "", "score": 1, "start": 0, "end": 0}, "Where?", TEXT) is None


@pytest.mark.parametrize("question, context", [("", TEXT), ("Where?", " ")])
def test_answer_question_needs_both_inputs(question, context):
    with pytest.raises(HFError):
        answer_question(fake_qa, question, context)


# --- command line -----------------------------------------------------------------------------------------------


def test_cli_prints_sentiment_and_passes_the_model_on(capsys):
    loader = loader_for(fake_sentiment)
    assert main(["sentiment", "good day", "bad day", "--model", "m"], loader=loader) == 0
    assert capsys.readouterr().out.splitlines() == ["POSITIVE   0.900  good day", "NEGATIVE   0.900  bad day"]
    assert loader.calls == [("sentiment", "m")]


def test_cli_reads_one_text_per_line_from_stdin(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("good\n\nbad\n"))
    assert main(["sentiment", "-", "--json"], loader=loader_for(fake_sentiment)) == 0
    assert [row["text"] for row in json.loads(capsys.readouterr().out)] == ["good", "bad"]


def test_cli_lists_entities(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(TEXT))
    assert main(["ner", "-", "--min-score", "0.5"], loader=loader_for(fake_ner)) == 0
    assert capsys.readouterr().out.strip() == "PER    0.990  Ada Lovelace"


def test_cli_says_when_there_are_no_entities(capsys):
    assert main(["ner", "nothing here"], loader=loader_for(lambda text: [])) == 0
    assert capsys.readouterr().out.strip() == "no entities found"


def test_cli_answers_from_a_context_file(tmp_path, capsys):
    source = tmp_path / "notes.txt"
    source.write_text(TEXT, encoding="utf-8")
    assert main(["qa", "Where?", "--context-file", str(source)], loader=loader_for(fake_qa)) == 0
    assert capsys.readouterr().out.strip() == "London  (score 0.800, characters 40-46)"


def test_cli_json_answer_and_no_answer(capsys):
    args = ["qa", "Where?", "--context", TEXT, "--json"]
    assert main(args, loader=loader_for(fake_qa)) == 0
    assert json.loads(capsys.readouterr().out)["text"] == "London"
    assert main([*args, "--min-score", "0.9"], loader=loader_for(fake_qa)) == 0
    assert json.loads(capsys.readouterr().out) is None


@pytest.mark.parametrize("argv", [["sentiment", " "], ["ner", ""], ["qa", "Where?", "--context", ""]])
def test_cli_checks_the_input_before_loading_a_model(argv, capsys):
    assert main(argv, loader=no_loading) == 1
    assert "empty" in capsys.readouterr().err


def test_cli_reports_a_missing_file(tmp_path, capsys):
    assert main(["qa", "Where?", "--context-file", str(tmp_path / "none.txt")], loader=no_loading) == 1
    assert "failed:" in capsys.readouterr().err


def test_cli_reports_a_loading_problem(capsys):
    def loader(task, model):
        raise HFError("no backend")

    assert main(["ner", "text"], loader=loader) == 1
    assert "failed: no backend" in capsys.readouterr().err


# --- real libraries, tiny local models (skipped unless torch and transformers are installed) --------------------


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Three randomly initialised BERT models built on disk: nothing is downloaded, and the outputs mean nothing."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

    words = "[PAD] [UNK] [CLS] [SEP] ada lovelace wrote the first program in london who it ? . filler".split()
    core = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    core.normalizer, core.pre_tokenizer = normalizers.Lowercase(), pre_tokenizers.Whitespace()
    core.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]", pad_token="[PAD]",
        model_max_length=48,
    )
    root = tmp_path_factory.mktemp("tiny")

    def save(task, cls, labels=()):
        torch.manual_seed(0)
        extra = {"id2label": dict(enumerate(labels)), "label2id": {v: i for i, v in enumerate(labels)}} if labels else {}
        config = transformers.BertConfig(
            vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
            max_position_embeddings=48, **extra,
        )
        cls(config).save_pretrained(root / task)
        tokenizer.save_pretrained(root / task)

    save("sentiment", transformers.BertForSequenceClassification, ["NEGATIVE", "POSITIVE"])
    save("ner", transformers.BertForTokenClassification, ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"])
    save("qa", transformers.BertForQuestionAnswering)
    return root


def test_real_sentiment_pipeline_truncates_long_text(tiny):
    results = analyze_sentiment(load("sentiment", str(tiny / "sentiment")), ["it", "filler " * 200])
    assert [r.label in ("NEGATIVE", "POSITIVE") for r in results] == [True, True]


def test_real_ner_pipeline_offsets_match_the_text(tiny):
    for entity in find_entities(load("ner", str(tiny / "ner")), TEXT):
        assert TEXT[entity.start : entity.end] == entity.text


@pytest.mark.parametrize("context", [TEXT, "filler " * 300 + TEXT])
def test_real_question_answering_quotes_the_context(tiny, context):
    answer = answer_question(load("qa", str(tiny / "qa")), "who wrote it ?", context)
    assert context[answer.start : answer.end] == answer.text
    assert 0 < answer.score <= 1
