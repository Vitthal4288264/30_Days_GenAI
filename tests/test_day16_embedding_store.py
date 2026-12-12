import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

import genai30
from genai30.llm.client import LLMError
from genai30.rag import (Chunk, Document, Embedder, VectorStore, api_embedder, chunk_document, hash_embedder)
from genai30.rag import store as store_module
from genai30.rag.store import unit

VECTORS = {"east": [3, 0], "north": [0, 5], "northeast": [2, 2], "west": [-1, 0], "q": [10, 0]}


def chunk(text, source="a.md", index=0, heading=""):
    return Chunk(text, source, index, 0, len(text), heading)


def table(vectors=VECTORS, name="table"):
    """An embedder that looks each text up, and records what it was asked to embed."""
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return [vectors[t] for t in texts]

    return Embedder(name, embed), calls


def make_store(*words, source="a.md", vectors=VECTORS):
    store = VectorStore(table(vectors)[0])
    store.index([chunk(w, source, i) for i, w in enumerate(words)])
    return store


def texts(hits):
    return [h.chunk.text for h in hits]


# -- unit vectors and search


def test_unit_scales_to_length_one_and_leaves_zero_alone():
    assert unit([3, 4]) == [0.6, 0.8]
    assert unit([0.3, 0.4]) == pytest.approx([0.6, 0.8])  # short vectors are scaled up too
    assert unit([0, 0]) == [0.0, 0.0]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_unit_rejects_numbers_that_are_not_finite(bad):
    with pytest.raises(ValueError, match="NaN or infinity"):
        unit([1.0, bad])


def test_search_ranks_by_angle_not_length():
    hits = make_store("north", "west", "northeast", "east").search("q", k=4)
    assert texts(hits) == ["east", "northeast", "north", "west"]
    assert [h.score for h in hits] == pytest.approx([1, 1 / math.sqrt(2), 0, -1])


def test_k_limits_the_hits_and_may_exceed_the_store():
    store = make_store("north", "east")
    assert texts(store.search("q", k=1)) == ["east"]
    assert len(store.search("q", k=10)) == 2


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_one_is_refused(k):
    with pytest.raises(ValueError, match="at least 1"):
        make_store("east").search("q", k=k)


def test_ties_go_by_source_then_position():
    store = VectorStore(table()[0])
    store.index([chunk("east", "b.md", 0), chunk("east", "a.md", 1), chunk("east", "a.md", 0)])
    assert [h.chunk.id for h in store.search("q")] == ["a.md#0", "a.md#1", "b.md#0"]


def test_searching_an_empty_store_does_not_call_the_embedder():
    embedder, calls = table()
    assert VectorStore(embedder).search("q") == []
    assert calls == []


def test_an_all_zero_query_scores_zero():
    store = make_store("east", vectors={"east": [1, 0], "nothing": [0, 0]})
    assert [h.score for h in store.search("nothing")] == [0]


def test_a_query_of_another_length_is_refused_not_truncated():
    store = make_store("east", vectors={"east": [1, 0], "long": [1, 0, 0]})
    with pytest.raises(ValueError, match="one length"):
        store.search("long")


# -- indexing


def test_the_heading_path_is_embedded_with_the_chunk():
    embedder, calls = table({"Guide > Install\n\nrun it": [1, 0]})
    VectorStore(embedder).index([chunk("run it", heading="Guide > Install")])
    assert calls == [["Guide > Install\n\nrun it"]]


def test_indexing_a_source_again_drops_its_old_chunks_and_keeps_other_sources():
    store = make_store("east", "north", "west")
    store.index([chunk("east", "b.md")])
    assert store.index([chunk("northeast", "a.md")]) == 1
    assert sorted((h.chunk.source, h.chunk.text) for h in store.search("q", k=9)) == [
        ("a.md", "northeast"), ("b.md", "east")]
    assert len(store) == 2


def test_two_chunks_with_one_id_are_refused():
    store = VectorStore(table()[0])
    with pytest.raises(ValueError, match="share an id"):
        store.index([chunk("east"), chunk("north")])
    assert len(store) == 0


def test_indexing_nothing_calls_nothing():
    embedder, calls = table()
    assert VectorStore(embedder).index([]) == 0
    assert calls == []


def test_a_failing_embedder_leaves_the_store_as_it_was():
    store = make_store("east", "north")
    with pytest.raises(KeyError):
        store.index([chunk("unknown word")])
    assert len(store) == 2 and texts(store.search("q", k=1)) == ["east"]


@pytest.mark.parametrize("vectors", [[[1.0, 0.0]], [[1.0, 0.0]] * 3])
def test_the_wrong_number_of_vectors_is_refused(vectors):
    store = VectorStore(Embedder("bad", lambda _: vectors))
    with pytest.raises(ValueError, match="vectors for 2 texts"):
        store.index([chunk("x", index=0), chunk("y", index=1)])


@pytest.mark.parametrize("second", [[1.0, 0.0, 0.0], []])
def test_vectors_of_different_lengths_are_refused(second):
    store = VectorStore(table({"x": [1.0, 0.0], "y": second})[0])
    with pytest.raises(ValueError, match="one length"):
        store.index([chunk("x", index=0), chunk("y", index=1)])
    assert len(store) == 0


def test_empty_vectors_are_refused():
    store = VectorStore(table({"x": []})[0])
    with pytest.raises(ValueError, match="above 0"):
        store.index([chunk("x")])


def test_a_new_source_must_match_the_stored_length():
    store = make_store("east", vectors={"east": [1, 0], "long": [1, 0, 0]})
    with pytest.raises(ValueError, match="one length"):
        store.index([chunk("long", "b.md")])
    assert len(store) == 1


def test_remove_forgets_one_source():
    store = make_store("east", "north")
    store.index([chunk("west", "b.md")])
    assert store.remove("a.md") == 2
    assert store.remove("a.md") == 0
    assert texts(store.search("q")) == ["west"]


# -- the offline embedder


def test_hash_embedder_counts_words_ignoring_case_and_punctuation():
    embedder = hash_embedder(64)
    loud, quiet = embedder.embed(["Install, INSTALL!", "install install"])
    assert embedder.name == "hash-64"
    assert loud == quiet and len(loud) == 64 and sum(loud) == 2
    assert sum(embedder.embed([""])[0]) == 0


def test_hash_embedder_ranks_shared_words_first():
    store = VectorStore(hash_embedder())
    store.index([chunk("refunds take five days", "money.md"), chunk("install the tool with pip", "setup.md")])
    assert store.search("how to install with pip")[0].chunk.source == "setup.md"


def test_hash_embedder_refuses_a_size_below_one():
    with pytest.raises(ValueError):
        hash_embedder(0)


def test_hash_embedder_gives_the_same_vectors_in_another_process():
    code = "from genai30.rag import hash_embedder; print(hash_embedder(32).embed(['alpha beta gamma'])[0])"
    root = str(Path(genai30.__file__).resolve().parent.parent)
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=root)
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert json.loads(out.stdout) == hash_embedder(32).embed(["alpha beta gamma"])[0]


# -- persistence


def test_a_saved_store_loads_with_the_same_hits(tmp_path):
    store = VectorStore(hash_embedder())
    document = Document("# Guide\n\n## Install\n\nUse pip to install.\n\n## Refunds\n\nMoney back in a week.", "g.md")
    store.index(chunk_document(document, "heading", size=200, overlap=0))
    store.save(tmp_path / "store.json")
    loaded = VectorStore.load(tmp_path / "store.json", hash_embedder())
    assert len(loaded) == len(store) > 1
    assert loaded.search("install with pip") == store.search("install with pip")
    assert loaded.search("install with pip")[0].chunk.heading == "Guide > Install"


def test_save_writes_one_readable_json_file_and_keeps_unicode(tmp_path):
    word = "caf" + chr(0xE9)
    store = VectorStore(table({word: [1, 1]})[0])
    store.index([chunk(word)])
    store.save(str(tmp_path / "store.json"))
    raw = (tmp_path / "store.json").read_text(encoding="utf-8")
    assert word in raw and json.loads(raw)["embedder"] == "table"
    assert [p.name for p in tmp_path.iterdir()] == ["store.json"]


def test_an_empty_store_round_trips(tmp_path):
    VectorStore(table()[0]).save(tmp_path / "s.json")
    assert len(VectorStore.load(tmp_path / "s.json", table()[0])) == 0


def test_a_store_built_by_another_embedder_is_refused(tmp_path):
    make_store("east").save(tmp_path / "s.json")
    with pytest.raises(ValueError, match="built with 'table', not 'hash-256'"):
        VectorStore.load(tmp_path / "s.json", hash_embedder())


def test_a_failed_save_keeps_the_old_file_and_leaves_no_temporary_one(tmp_path, monkeypatch):
    path = tmp_path / "s.json"
    make_store("east").save(path)
    before = path.read_bytes()

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(store_module.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        make_store("north", "west").save(path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["s.json"]


ROW = {"text": "x", "source": "a", "index": 0, "start": 0, "end": 1}


@pytest.mark.parametrize("content", [
    "not json", "[]", "null", "{}", '{"embedder": "table"}',
    json.dumps({"embedder": "table", "rows": [ROW]}),
    json.dumps({"embedder": "table", "rows": [dict(ROW, vector=["a"])]}),
    json.dumps({"embedder": "table", "rows": [dict(ROW, vector=None)]}),
])
def test_a_file_that_is_not_a_store_is_refused(tmp_path, content):
    (tmp_path / "s.json").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="not a vector store file"):
        VectorStore.load(tmp_path / "s.json", table()[0])


def test_a_file_with_uneven_vectors_is_refused(tmp_path):
    rows = [dict(ROW, vector=[1.0]), dict(ROW, index=1, vector=[1.0, 0.0])]
    (tmp_path / "s.json").write_text(json.dumps({"embedder": "table", "rows": rows}), encoding="utf-8")
    with pytest.raises(ValueError, match="one length"):
        VectorStore.load(tmp_path / "s.json", table()[0])


def test_loading_a_missing_file_says_so(tmp_path):
    with pytest.raises(FileNotFoundError):
        VectorStore.load(tmp_path / "nope.json", table()[0])


# -- the API embedder, with fake transports only


def server(shape=lambda rows: rows):
    """Answers /embeddings with [length of text, 1] per input and records each request."""
    requests = []

    def transport(url, headers, payload):
        requests.append((url, headers, payload))
        rows = [{"index": i, "embedding": [len(t), 1]} for i, t in enumerate(payload["input"])]
        return {"data": shape(rows)}

    return transport, requests


def test_api_embedder_posts_to_the_embeddings_endpoint():
    transport, requests = server()
    embedder = api_embedder("openai", model="m1", api_key="k", transport=transport)
    assert embedder.embed(["ab", "abc"]) == [[2, 1], [3, 1]]
    url, headers, payload = requests[0]
    assert url == "https://api.openai.com/v1/embeddings"
    assert headers["Authorization"] == "Bearer k"
    assert payload == {"model": "m1", "input": ["ab", "abc"]}
    assert embedder.name == "openai:m1"


def test_api_embedder_reads_model_and_key_from_the_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_EMBED_MODEL", "from-env")
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret")
    transport, requests = server()
    api_embedder("openrouter", transport=transport).embed(["a"])
    assert requests[0][2]["model"] == "from-env"
    assert requests[0][1]["Authorization"] == "Bearer secret"


def test_a_local_server_needs_no_key():
    transport, requests = server()
    api_embedder(model="m", transport=transport).embed(["a"])
    assert "Authorization" not in requests[0][1]


def test_a_fake_transport_needs_no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    transport, requests = server()
    api_embedder("openai", model="m", transport=transport).embed(["a"])
    assert "Authorization" not in requests[0][1]


def test_api_embedder_sends_batches_and_joins_them_in_order():
    transport, requests = server()
    vectors = api_embedder(model="m", transport=transport, batch_size=2).embed(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [r[2]["input"] for r in requests] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert [v[0] for v in vectors] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("shape", [
    lambda rows: rows[::-1],
    lambda rows: [{"embedding": r["embedding"]} for r in rows],
])
def test_api_embedder_follows_the_index_or_else_the_order(shape):
    embedder = api_embedder(model="m", transport=server(shape)[0])
    assert embedder.embed(["a", "bb", "ccc"]) == [[1, 1], [2, 1], [3, 1]]


@pytest.mark.parametrize("shape", [
    lambda rows: rows[:1],
    lambda rows: rows + rows[:1],
    lambda rows: [rows[0], dict(rows[1], index=0)],
    lambda rows: [rows[0], dict(rows[1], index=7)],
])
def test_missing_or_repeated_rows_are_refused(shape):
    embedder = api_embedder(model="m", transport=server(shape)[0])
    with pytest.raises(LLMError, match="expected embeddings"):
        embedder.embed(["a", "bb"])


@pytest.mark.parametrize("reply", [{}, [], {"data": None}, {"data": [1]}, {"data": [{}]}])
def test_a_reply_of_the_wrong_shape_is_refused(reply):
    embedder = api_embedder(model="m", transport=lambda *_: reply)
    with pytest.raises(LLMError, match="unexpected response shape"):
        embedder.embed(["a"])


def test_api_embedder_configuration_errors(monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_EMBED_MODEL", "OLLAMA_EMBED_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(LLMError, match="unknown provider"):
        api_embedder("nope", model="m")
    with pytest.raises(LLMError, match="OLLAMA_EMBED_MODEL"):
        api_embedder()
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        api_embedder("openai", model="m")
    with pytest.raises(ValueError, match="batch_size"):
        api_embedder(model="m", batch_size=0)


def test_the_store_works_with_the_api_embedder():
    store = VectorStore(api_embedder(model="m", transport=server()[0]))
    store.index([chunk("a", index=0), chunk("abcdefgh", index=1)])
    assert store.search("abcdefgh", k=1)[0].chunk.text == "abcdefgh"
