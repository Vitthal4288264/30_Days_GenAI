import dataclasses
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

import genai30
from genai30.rag import (FORMATS, Chunk, Document, LoaderError, chunk_document, chunk_documents, find_headings,
                         fixed_chunks, from_jsonl, heading_chunks, html_to_text, load_directory, load_file,
                         normalize, recursive_chunks, summarize, to_jsonl)
from genai30.rag import loader as loader_module
from genai30.rag.__main__ import format_table, main

BOM = chr(0xFEFF)  # built with chr() so the test file holds no invisible characters
E_ACUTE, SMILE = chr(0xE9), chr(0x1F600)
ALPHABET = "abcdefghijklmnopqrstuvwxyz"


# ---------------------------------------------------------------- helpers

def check_chunks(text, chunks, size, overlap=None):
    """The promises every chunker makes."""
    for number, c in enumerate(chunks):
        assert text[c.start:c.end] == c.text, "a chunk is an exact slice of the document"
        assert c.index == number
        assert c.text == c.text.strip() and c.text
        assert len(c.text) <= size
    for a, b in zip(chunks, chunks[1:]):
        assert b.start > a.start and b.end > a.end, "chunks move forward"
        if overlap is not None:
            assert a.end - b.start <= overlap
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end))
    assert {i for i, ch in enumerate(text) if not ch.isspace()} <= covered, "no text is lost"


def squash(text):
    return "".join(text.split())


def random_text(rng, words=60):
    vocabulary = ["alpha", "be", "cat", "dogma", "eel", "fig", "gnu", "hippopotamus", "ibis", "Zebra.", "x"]
    glue = [" ", " ", " ", " ", "\n", "\n\n", ". ", "  "]
    return "".join(rng.choice(vocabulary) + rng.choice(glue) for _ in range(words))


def random_markdown(rng, sections=6):
    parts = []
    for number in range(sections):
        parts.append("#" * rng.randint(1, 4) + f" Section {number}\n\n")
        for _ in range(rng.randint(1, 3)):
            parts.append(random_text(rng, rng.randint(3, 40)).strip() + "\n\n")
        if rng.random() < 0.3:
            parts.append("```\n# a comment, not a heading\nx = 1\n```\n\n")
    return "".join(parts)


def heads(text):
    return [(level, title) for _, level, title in find_headings(text)]


def make_pdf(pages):
    """A tiny valid PDF, one line of Helvetica text per page."""
    count = len(pages)
    objects = {1: b"<< /Type /Catalog /Pages 2 0 R >>",
               2: f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(count))}] /Count {count} >>".encode(),
               3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"}
    for i, line in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({line}) Tj ET".encode()
        objects[4 + 2 * i] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
                              "/Resources << /Font << /F1 3 0 R >> >> >>").encode()
        objects[5 + 2 * i] = b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
    out, offsets = b"%PDF-1.4\n", {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n".encode() + objects[number] + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    out += b"".join(b"%010d 00000 n \n" % offsets[number] for number in sorted(offsets))
    return out + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


# ---------------------------------------------------------------- Document and normalize

def test_normalize_line_endings():
    assert normalize("a\r\nb\rc\nd") == "a\nb\nc\nd"


def test_normalize_drops_leading_bom_and_nul_only():
    assert normalize(BOM + BOM + "a\x00b") == "ab"
    assert normalize("a" + BOM + "b") == "a" + BOM + "b"


def test_normalize_leaves_other_whitespace_alone():
    assert normalize("  a\t\n\n  b  ") == "  a\t\n\n  b  "


def test_document_fields_and_default_metadata():
    document = Document("text", "a.txt")
    assert (document.text, document.source, document.metadata) == ("text", "a.txt", {})


def test_document_metadata_is_not_shared_between_documents():
    a, b = Document("x", "a"), Document("x", "b")
    a.metadata["k"] = 1
    assert b.metadata == {}


def test_document_equality_ignores_metadata():
    assert Document("x", "a", {"k": 1}) == Document("x", "a", {"k": 2})
    assert Document("x", "a") != Document("x", "b")


def test_document_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Document("x", "a").text = "y"


@pytest.mark.parametrize("text, source, error", [(None, "a", TypeError), (5, "a", TypeError), ("x", "", ValueError),
                                                 ("x", None, ValueError), ("x", 3, ValueError)])
def test_document_validates(text, source, error):
    with pytest.raises(error):
        Document(text, source)


def test_empty_text_is_a_valid_document():
    assert Document("", "a").text == ""


# ---------------------------------------------------------------- html_to_text

def test_headings_become_hashes():
    html = "".join(f"<h{n}>H{n}</h{n}>" for n in range(1, 7))
    assert html_to_text(html)[0] == "\n\n".join("#" * n + f" H{n}" for n in range(1, 7))


def test_heading_then_paragraph():
    assert html_to_text("<h1>Title</h1><p>Body text.</p>")[0] == "# Title\n\nBody text."


def test_heading_spaces_are_trimmed():
    assert html_to_text("<h2>  Spaced   out  </h2>")[0] == "## Spaced out"


def test_inline_tags_do_not_split_words_or_lose_spaces():
    assert html_to_text("<p>Hello <b>big</b> world</p>")[0] == "Hello big world"
    assert html_to_text("<p>bo<b>l</b>d</p>")[0] == "bold"


def test_links_keep_their_text_only():
    assert html_to_text('<p>See <a href="http://x.example/a">the docs</a>.</p>')[0] == "See the docs."


def test_br_makes_a_line_break():
    assert html_to_text("<p>Hello<br>World<br/>!</p>")[0] == "Hello\nWorld\n!"


def test_whitespace_in_source_html_is_collapsed():
    assert html_to_text("<p>a\n   b\t\tc</p>")[0] == "a b c"


def test_list_items():
    assert html_to_text("<ul><li>one</li><li>two</li></ul><ol><li>three</li></ol>")[0] == "- one\n- two\n\n- three"


def test_table_cells_use_a_bar():
    html = "<table><tr><th>Name</th><th>Qty</th></tr><tr><td>Tea</td><td>2</td></tr></table>"
    assert html_to_text(html)[0] == "Name | Qty\nTea | 2"


def test_pre_becomes_a_fenced_block_and_keeps_indentation():
    html = "<p>Run:</p><pre>\ndef f():\n    # a comment\n    return 1\n</pre><p>Done</p>"
    assert html_to_text(html)[0] == "Run:\n\n```\ndef f():\n    # a comment\n    return 1\n```\n\nDone"


def test_code_in_pre_is_not_taken_for_a_heading_later():
    text = html_to_text("<h1>A</h1><pre># not a heading\n</pre><h2>B</h2><p>x</p>")[0]
    assert heads(text) == [(1, "A"), (2, "B")]


def test_script_style_noscript_template_and_svg_are_dropped():
    html = ("<p>a</p><script>var x = '<h1>no</h1>';</script><style>p { color: red }</style>"
            "<noscript>turn on js</noscript><template><p>t</p></template><svg><text>s</text></svg><p>b</p>")
    assert html_to_text(html)[0] == "a\n\nb"


def test_entities_are_decoded():
    assert html_to_text("<p>Fish &amp; chips &lt;3 caf&#233; &eacute;</p>")[0] == f"Fish & chips <3 caf{E_ACUTE} {E_ACUTE}"


def test_title_is_returned_apart_from_the_text():
    text, title = html_to_text("<html><head><title>  My   Page </title></head><body><p>x</p></body></html>")
    assert (text, title) == ("x", "My Page")


def test_no_title_gives_empty_title():
    assert html_to_text("<p>x</p>")[1] == ""


def test_blocks_never_leave_more_than_one_blank_line():
    html = "<div><div><p>a</p></div></div><hr><ul><li>b</li></ul><table><tr><td>c</td></tr></table><p></p><p>d</p>"
    assert "\n\n\n" not in html_to_text(html)[0]


@pytest.mark.parametrize("html, expected", [("", ""), ("   \n ", ""), ("<p></p>", ""), ("plain text", "plain text"),
                                            ("<p>One<p>Two", "One\n\nTwo"), ("</div></div>text", "text"),
                                            ("<p>a</p><hr><p>b</p>", "a\n\nb"), ("<b>unclosed", "unclosed")])
def test_odd_html_does_not_raise(html, expected):
    assert html_to_text(html)[0] == expected


def test_html_output_feeds_the_heading_chunker():
    text = html_to_text("<h1>A</h1><p>x</p><h2>B</h2><p>y</p>")[0]
    assert text == "# A\n\nx\n\n## B\n\ny"
    assert [c.heading for c in heading_chunks(text, size=50, overlap=0)] == ["A", "A > B"]


# ---------------------------------------------------------------- load_file

def test_load_text_file(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("hello\nworld", encoding="utf-8")
    document = load_file(path)
    assert document == Document("hello\nworld", str(path))
    assert document.metadata == {"format": "text"}


def test_load_markdown_normalizes_crlf_and_bom(tmp_path):
    path = tmp_path / "a.md"
    path.write_bytes(b"\xef\xbb\xbf# Title\r\nbody\r\n")
    document = load_file(path)
    assert document.text == "# Title\nbody\n"
    assert document.metadata == {"format": "markdown"}


def test_load_html_file_converts_and_keeps_title(tmp_path):
    path = tmp_path / "page.HTML"
    path.write_text("<title>T</title><h1>Hi</h1><p>there</p>", encoding="utf-8")
    document = load_file(path)
    assert document.text == "# Hi\n\nthere"
    assert document.metadata == {"format": "html", "title": "T"}


def test_load_file_uses_the_given_source(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("x", encoding="utf-8")
    assert load_file(path, source="notes/a.txt").source == "notes/a.txt"


def test_load_file_accepts_a_string_path_and_an_uppercase_suffix(tmp_path):
    path = tmp_path / "A.TXT"
    path.write_text("x", encoding="utf-8")
    assert load_file(str(path)).text == "x"


def test_load_file_unsupported_type(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(LoaderError) as info:
        load_file(path)
    assert ".csv" in str(info.value) and ".md" in str(info.value)
    assert info.value.path == str(path) and "unsupported" in info.value.reason


def test_load_file_without_a_suffix(tmp_path):
    path = tmp_path / "README"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(LoaderError, match=r"\(none\)"):
        load_file(path)


def test_load_file_missing(tmp_path):
    with pytest.raises(LoaderError, match="cannot read"):
        load_file(tmp_path / "nope.txt")


def test_load_file_not_utf8(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"caf\xe9")
    with pytest.raises(LoaderError, match="UTF-8"):
        load_file(path)


def test_load_file_keeps_non_ascii_text(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text(f"caf{E_ACUTE} {SMILE}", encoding="utf-8")
    assert load_file(path).text == f"caf{E_ACUTE} {SMILE}"


def test_load_empty_file_gives_an_empty_document(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("", encoding="utf-8")
    assert load_file(path).text == ""


def test_supported_formats():
    assert set(FORMATS) == {".txt", ".rst", ".md", ".markdown", ".html", ".htm", ".pdf"}


# ---------------------------------------------------------------- PDF (optional pypdf)

def test_pdf_without_pypdf_explains_what_to_install(tmp_path, monkeypatch):
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4")
    monkeypatch.setitem(sys.modules, "pypdf", None)  # makes "import pypdf" raise ImportError
    with pytest.raises(LoaderError, match="pypdf"):
        load_file(path)


def test_pdf_pages_become_paragraphs(tmp_path):
    pytest.importorskip("pypdf")
    path = tmp_path / "a.pdf"
    path.write_bytes(make_pdf(["First page text", "Second page text"]))
    document = load_file(path)
    assert document.text == "First page text\n\nSecond page text"
    assert document.metadata == {"format": "pdf", "pages": 2}


def test_pdf_that_is_not_a_pdf(tmp_path):
    pytest.importorskip("pypdf")
    path = tmp_path / "a.pdf"
    path.write_bytes(b"this is not a pdf at all")
    with pytest.raises(LoaderError, match="cannot read PDF"):
        load_file(path)


def test_missing_pdf(tmp_path):
    pytest.importorskip("pypdf")
    with pytest.raises(LoaderError, match="cannot read PDF"):
        load_file(tmp_path / "gone.pdf")


def test_importing_the_package_does_not_import_pypdf():
    code = "import sys, genai30.rag; print([m for m in ('pypdf', 'torch', 'transformers') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=subprocess_env(), check=True)
    assert out.stdout.strip() == "[]"


# ---------------------------------------------------------------- load_directory

def build_folder(root):
    (root / "sub" / "deep").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / ".hidden").mkdir()
    files = {"b.md": "# B\nbody", "a.txt": "alpha", "sub/c.html": "<h1>C</h1><p>c</p>", "sub/deep/d.md": "deep",
             ".git/config.txt": "no", ".hidden/x.md": "no", ".secret.md": "no", "image.png": "no", "data.csv": "no"}
    for name, content in files.items():
        (root / name).write_text(content, encoding="utf-8")


def test_directory_is_loaded_recursively_in_sorted_order(tmp_path):
    build_folder(tmp_path)
    assert [d.source for d in load_directory(tmp_path)] == ["a.txt", "b.md", "sub/c.html", "sub/deep/d.md"]


def test_directory_is_sorted_by_path_not_by_file_name(tmp_path):
    (tmp_path / "z").mkdir()
    (tmp_path / "z" / "a.txt").write_text("in z", encoding="utf-8")
    (tmp_path / "b.txt").write_text("top", encoding="utf-8")
    assert [d.source for d in load_directory(tmp_path)] == ["b.txt", "z/a.txt"]


def test_directory_sources_are_relative_and_use_slashes(tmp_path):
    build_folder(tmp_path)
    documents = {d.source: d for d in load_directory(tmp_path)}
    assert all(not Path(s).is_absolute() and "\\" not in s for s in documents)
    assert documents["sub/c.html"].text == "# C\n\nc"


def test_directory_ignores_hidden_files_and_folders_and_other_types(tmp_path):
    build_folder(tmp_path)
    assert not {d.source for d in load_directory(tmp_path)} & {".git/config.txt", ".hidden/x.md", ".secret.md", "image.png"}


@pytest.mark.parametrize("suffixes", [["md"], [".md"], [".MD"], ("md",)])
def test_directory_suffix_filter(tmp_path, suffixes):
    build_folder(tmp_path)
    assert [d.source for d in load_directory(tmp_path, suffixes=suffixes)] == ["b.md", "sub/deep/d.md"]


def test_directory_reports_skipped_files_and_keeps_going(tmp_path):
    (tmp_path / "good.txt").write_text("fine", encoding="utf-8")
    (tmp_path / "bad.txt").write_bytes(b"\xff\xfe\xfa")
    (tmp_path / "blank.md").write_text(" \n\n ", encoding="utf-8")
    (tmp_path / "empty.html").write_text("<script>x</script>", encoding="utf-8")
    skipped = []
    assert [d.source for d in load_directory(tmp_path, skipped=skipped)] == ["good.txt"]
    reasons = dict(skipped)
    assert set(reasons) == {"bad.txt", "blank.md", "empty.html"}
    assert "UTF-8" in reasons["bad.txt"] and reasons["blank.md"] == "no text" and reasons["empty.html"] == "no text"


def test_directory_without_a_skipped_list_still_skips(tmp_path):
    (tmp_path / "good.txt").write_text("fine", encoding="utf-8")
    (tmp_path / "bad.txt").write_bytes(b"\xff")
    assert len(load_directory(tmp_path)) == 1


def test_directory_explicit_unsupported_suffix_is_reported(tmp_path):
    (tmp_path / "a.csv").write_text("x", encoding="utf-8")
    skipped = []
    assert load_directory(tmp_path, suffixes=["csv"], skipped=skipped) == []
    assert skipped and skipped[0][0] == "a.csv" and "unsupported" in skipped[0][1]


def test_directory_empty_folder(tmp_path):
    assert load_directory(tmp_path) == []


def test_directory_that_is_not_a_folder(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    with pytest.raises(LoaderError, match="not a folder"):
        load_directory(tmp_path / "a.txt")
    with pytest.raises(LoaderError):
        load_directory(tmp_path / "missing")


# ---------------------------------------------------------------- fixed_chunks

def test_fixed_chars_with_overlap():
    chunks = fixed_chunks(ALPHABET, size=10, overlap=3)
    assert [c.text for c in chunks] == ["abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"]
    assert [(c.start, c.end) for c in chunks] == [(0, 10), (7, 17), (14, 24), (21, 26)]


def test_fixed_without_overlap_is_a_partition():
    chunks = fixed_chunks(ALPHABET, size=10, overlap=0)
    assert [c.text for c in chunks] == ["abcdefghij", "klmnopqrst", "uvwxyz"]
    assert "".join(c.text for c in chunks) == ALPHABET


def test_fixed_short_text_is_one_chunk():
    assert [c.text for c in fixed_chunks("short", size=50, overlap=10)] == ["short"]


def test_fixed_text_of_exactly_size_has_no_extra_tail():
    assert [c.text for c in fixed_chunks("abcdefghij", size=10, overlap=4)] == ["abcdefghij"]


def test_fixed_last_window_reaches_the_end_and_adds_new_text():
    text = ALPHABET[:24]
    chunks = fixed_chunks(text, size=10, overlap=3)
    assert chunks[-1].end == 24 and [(c.start, c.end) for c in chunks] == [(0, 10), (7, 17), (14, 24)]
    for a, b in zip(chunks, chunks[1:]):
        assert b.end > a.end


def test_fixed_one_character_windows():
    assert [c.text for c in fixed_chunks("abc", size=1, overlap=0)] == ["a", "b", "c"]


def test_fixed_cuts_words_in_half():
    text = "the quick brown fox jumps over"
    chunks = fixed_chunks(text, size=8, overlap=0)
    assert [c.text for c in chunks] == ["the quic", "k brown", "fox jump", "s over"]  # "quick" and "jumps" are cut
    assert summarize(chunks, {"": text}).mid_word_edges == 4


def test_fixed_words_with_overlap():
    chunks = fixed_chunks("one two three four five six seven", size=3, overlap=1, unit="words")
    assert [c.text for c in chunks] == ["one two three", "three four five", "five six seven"]


def test_fixed_words_keep_inner_whitespace_and_offsets():
    text = "a  b\nc d"
    chunks = fixed_chunks(text, size=2, overlap=0, unit="words")
    assert [c.text for c in chunks] == ["a  b", "c d"]
    assert [(c.start, c.end) for c in chunks] == [(0, 4), (5, 8)]


def test_fixed_words_last_window():
    chunks = fixed_chunks("a b c d e", size=3, overlap=1, unit="words")
    assert [c.text for c in chunks] == ["a b c", "c d e"]


@pytest.mark.parametrize("unit", ["chars", "words"])
@pytest.mark.parametrize("text", ["", " ", "\n\n  \t "])
def test_fixed_blank_text_gives_no_chunks(text, unit):
    assert fixed_chunks(text, size=5, overlap=1, unit=unit) == []


def test_fixed_trims_whitespace_at_the_edges():
    chunks = fixed_chunks("aaaa    bbbb", size=6, overlap=0)
    assert [c.text for c in chunks] == ["aaaa", "bbbb"]


def test_fixed_drops_a_window_that_is_all_whitespace():
    assert [c.text for c in fixed_chunks("ab" + " " * 20 + "cd", size=5, overlap=0)] == ["ab", "cd"]


def test_fixed_defaults():
    chunks = fixed_chunks("x" * 1000)
    assert [(c.start, c.end) for c in chunks] == [(0, 500), (450, 950), (900, 1000)]


def test_fixed_source_index_and_id():
    chunks = fixed_chunks(ALPHABET, size=10, overlap=0, source="notes/a.md")
    assert [c.id for c in chunks] == ["notes/a.md#0", "notes/a.md#1", "notes/a.md#2"]
    assert {c.source for c in chunks} == {"notes/a.md"} and {c.heading for c in chunks} == {""}


def test_fixed_offsets_count_characters_not_bytes():
    text = f"caf{E_ACUTE} {SMILE} bar " * 6
    chunks = fixed_chunks(text, size=7, overlap=2)
    check_chunks(text, chunks, 7, 2)


@pytest.mark.parametrize("size", [0, -1, 2.5, "5", None, True])
def test_fixed_rejects_bad_size(size):
    with pytest.raises(ValueError, match="size"):
        fixed_chunks("text", size=size, overlap=0)


@pytest.mark.parametrize("overlap", [10, 11, -1, 1.5, "1", None, True])
def test_fixed_rejects_bad_overlap(overlap):
    with pytest.raises(ValueError, match="overlap"):
        fixed_chunks("text", size=10, overlap=overlap)


def test_fixed_rejects_bad_unit_and_text():
    with pytest.raises(ValueError, match="unit"):
        fixed_chunks("text", unit="tokens")
    with pytest.raises(TypeError):
        fixed_chunks(None)
    with pytest.raises(TypeError):
        fixed_chunks(b"bytes")


@pytest.mark.parametrize("unit", ["chars", "words"])
def test_fixed_random_texts_keep_the_promises(unit):
    for seed in range(40):
        rng = random.Random(seed)
        text = random_text(rng, rng.randint(1, 80))
        size, overlap = rng.choice([(5, 0), (8, 3), (20, 5), (50, 49), (200, 20)])
        chunks = fixed_chunks(text, size=size, overlap=overlap, unit=unit)
        if unit == "chars":
            check_chunks(text, chunks, size, overlap)
        else:
            for c in chunks:
                assert text[c.start:c.end] == c.text and len(c.text.split()) <= size
            assert {w for c in chunks for w in c.text.split()} == set(text.split())


def test_fixed_without_overlap_loses_and_repeats_nothing():
    for seed in range(20):
        text = random_text(random.Random(seed), 50)
        assert squash("".join(c.text for c in fixed_chunks(text, size=17, overlap=0))) == squash(text)


# ---------------------------------------------------------------- recursive_chunks

def test_recursive_short_text_is_one_trimmed_chunk():
    chunks = recursive_chunks("  hello world \n", size=100, overlap=10)
    assert [(c.text, c.start, c.end) for c in chunks] == [("hello world", 2, 13)]


def test_recursive_prefers_paragraph_breaks():
    text = "A" * 40 + "\n\n" + "B" * 40 + "\n\n" + "C" * 40
    chunks = recursive_chunks(text, size=90, overlap=0)
    assert [c.text for c in chunks] == ["A" * 40 + "\n\n" + "B" * 40, "C" * 40]


def test_recursive_uses_line_breaks_inside_a_long_paragraph():
    text = "\n".join(f"line number {n:02d}" for n in range(10))
    chunks = recursive_chunks(text, size=40, overlap=0)
    assert all(c.text.startswith("line") and c.text[-2:].isdigit() for c in chunks)
    assert len(chunks) == 5 and chunks[0].text == "line number 00\nline number 01"


def test_recursive_uses_sentences_and_keeps_the_full_stop():
    text = "First sentence here. Second sentence here. Third sentence here."
    chunks = recursive_chunks(text, size=30, overlap=0)
    assert [c.text for c in chunks] == ["First sentence here.", "Second sentence here.", "Third sentence here."]


def test_recursive_falls_back_to_words_then_to_a_hard_cut():
    assert [c.text for c in recursive_chunks("aaa bbb ccc ddd", size=7, overlap=0)] == ["aaa bbb", "ccc ddd"]
    assert [c.text for c in recursive_chunks("x" * 25, size=10, overlap=0)] == ["x" * 10, "x" * 10, "x" * 5]


def test_recursive_long_word_among_short_ones():
    text = "short " + "y" * 23 + " tail"
    chunks = recursive_chunks(text, size=10, overlap=0)
    assert [c.text for c in chunks] == ["short", "y" * 10, "y" * 10, "yyy tail"]


def test_recursive_overlap_is_made_of_whole_lines():
    text = "\n".join(f"line{n:02d}" for n in range(8))  # lines of 6 characters
    chunks = recursive_chunks(text, size=20, overlap=8)
    assert [c.text for c in chunks][:2] == ["line00\nline01\nline02", "line02\nline03\nline04"]
    for a, b in zip(chunks, chunks[1:]):
        assert text[b.start:a.end] == a.text.split("\n")[-1]  # one whole line is repeated


def test_recursive_overlap_can_equal_a_line_exactly():
    text = "\n".join(f"line{n:02d}" for n in range(8))
    chunks = recursive_chunks(text, size=20, overlap=6)
    assert [c.text for c in chunks][:2] == ["line00\nline01\nline02", "line02\nline03\nline04"]
    assert recursive_chunks(text, size=20, overlap=5)[1].text.startswith("line03")  # 5 is too little for a 6 character line


def test_recursive_zero_overlap_repeats_nothing():
    text = random_text(random.Random(3), 80)
    chunks = recursive_chunks(text, size=30, overlap=0)
    assert all(b.start >= a.end for a, b in zip(chunks, chunks[1:]))
    assert squash("".join(c.text for c in chunks)) == squash(text)


def test_recursive_overlap_is_zero_when_one_piece_is_bigger_than_it():
    text = "\n".join(["p" * 30] * 4)
    chunks = recursive_chunks(text, size=65, overlap=10)
    assert all(b.start >= a.end for a, b in zip(chunks, chunks[1:]))


def test_recursive_drops_the_overlap_that_would_not_fit_with_the_next_piece():
    text = "\n".join(["q" * 15] * 3)
    chunks = recursive_chunks(text, size=20, overlap=19)
    assert [c.text for c in chunks] == ["q" * 15] * 3
    assert all(b.start >= a.end for a, b in zip(chunks, chunks[1:]))


def test_recursive_blank_runs_make_no_empty_chunks():
    chunks = recursive_chunks("a\n\n\n\n\n\nb\n\n\n\n", size=3, overlap=0)
    assert [c.text for c in chunks] == ["a", "b"]


@pytest.mark.parametrize("text", ["", "   ", "\n\n\n", " \t\n "])
def test_recursive_blank_text(text):
    assert recursive_chunks(text, size=5, overlap=0) == []


def test_recursive_custom_separators():
    chunks = recursive_chunks("aaa|bbb|ccc", size=7, overlap=0, separators=("|",))
    assert [c.text for c in chunks] == ["aaa|", "bbb|ccc"]


def test_recursive_no_separators_means_hard_cuts_only():
    assert [c.text for c in recursive_chunks("abcdefghij", size=4, overlap=0, separators=())] == ["abcd", "efgh", "ij"]


def test_recursive_ignores_an_empty_separator():
    chunks = recursive_chunks("aaa bbb ccc", size=7, overlap=0, separators=("", " "))
    assert [c.text for c in chunks] == ["aaa bbb", "ccc"]


def test_recursive_separator_only_at_the_very_end_is_not_a_cut():
    assert [c.text for c in recursive_chunks("abcdefgh\n\n", size=5, overlap=0)] == ["abcde", "fgh"]


def test_recursive_length_can_count_words():
    text = ". ".join(" ".join(f"w{s}{n}" for n in range(6)) for s in range(5)) + "."
    chunks = recursive_chunks(text, size=8, overlap=0, length=lambda s: len(s.split()))
    assert chunks and all(len(c.text.split()) <= 8 for c in chunks)
    assert squash("".join(c.text for c in chunks)) == squash(text)


def test_recursive_length_hard_cut_uses_the_measure():
    chunks = recursive_chunks("a" * 30, size=5, overlap=0, length=lambda s: len(s) // 2)
    assert [len(c.text) for c in chunks] == [11, 11, 8]


def test_recursive_length_that_is_never_small_enough_still_ends():
    chunks = recursive_chunks("abc", size=1, overlap=0, length=lambda s: 5)
    assert [c.text for c in chunks] == ["a", "b", "c"]


def test_recursive_is_deterministic():
    text = random_text(random.Random(9), 100)
    assert recursive_chunks(text, size=40, overlap=8) == recursive_chunks(text, size=40, overlap=8)


def test_recursive_defaults():
    text = " ".join(["word"] * 400)
    chunks = recursive_chunks(text)
    check_chunks(text, chunks, 500, 50)
    assert len(chunks) == 5


def test_recursive_source_and_ids():
    chunks = recursive_chunks("a\n\nb", size=1, overlap=0, source="x.txt")
    assert [c.id for c in chunks] == ["x.txt#0", "x.txt#1"]


def test_recursive_unicode_offsets():
    text = (f"caf{E_ACUTE} {SMILE} " * 5 + "\n\n") * 4
    check_chunks(text, recursive_chunks(text, size=25, overlap=6), 25, 6)


@pytest.mark.parametrize("kwargs, error", [({"size": 0}, ValueError), ({"overlap": 500}, ValueError),
                                           ({"overlap": -2}, ValueError), ({"length": 5}, TypeError),
                                           ({"separators": [1, 2]}, TypeError)])
def test_recursive_validates(kwargs, error):
    with pytest.raises(error):
        recursive_chunks("some text", **kwargs)
    with pytest.raises(TypeError):
        recursive_chunks(None)


def test_recursive_random_texts_keep_the_promises():
    for seed in range(80):
        rng = random.Random(seed)
        text = random_text(rng, rng.randint(1, 120))
        size, overlap = rng.choice([(14, 0), (14, 6), (20, 19), (40, 10), (120, 30), (400, 399)])
        check_chunks(text, recursive_chunks(text, size=size, overlap=overlap), size, overlap)


def test_recursive_never_cuts_a_word_that_fits():
    for seed in range(60):
        rng = random.Random(seed)
        text = random_text(rng, rng.randint(20, 120))
        chunks = recursive_chunks(text, size=rng.choice([14, 25, 60]), overlap=rng.choice([0, 5]))
        assert summarize(chunks, {"": text}).mid_word_edges == 0


def test_recursive_big_document():
    text = random_text(random.Random(1), 20000)
    chunks = recursive_chunks(text, size=500, overlap=50)
    check_chunks(text, chunks, 500, 50)
    assert len(chunks) > 100


# ---------------------------------------------------------------- find_headings

@pytest.mark.parametrize("text, expected", [
    ("# One", [(1, "One")]),
    ("###### Six", [(6, "Six")]),
    ("####### Seven", []),
    ("#NoSpace", []),
    ("   # Indented three", [(1, "Indented three")]),
    ("    # Indented four", []),
    ("## Closed ##", [(2, "Closed")]),
    ("# C#", [(1, "C#")]),
    ("# Trailing spaces   ", [(1, "Trailing spaces")]),
    ("#\tTab", [(1, "Tab")]),
    ("# ", []), ("#  ", []), ("#", []),
    ("Text # not a heading", []),
    ("# A\n\n## B\n\n# A again", [(1, "A"), (2, "B"), (1, "A again")]),
])
def test_find_headings(text, expected):
    assert heads(text) == expected


@pytest.mark.parametrize("text", [
    "```\n# in code\n```\n# real",
    "~~~\n# in code\n~~~\n# real",
    "```python\n# in code\n```  \n# real",
    "````\n```\n# still code\n```\n````\n# real",
    "```\n# code\n~~~\n# still code\n```\n# real",
    "```\n# code\n``` not a closing fence\n# still code\n```\n# real",
])
def test_headings_inside_fenced_code_are_ignored(text):
    assert heads(text) == [(1, "real")]


def test_an_unclosed_fence_swallows_the_rest():
    assert heads("# before\n```\n# a\n# b") == [(1, "before")]


def test_front_matter_is_skipped():
    text = "---\ntitle: x\n# a comment\n---\n# Real"
    assert heads(text) == [(1, "Real")]
    assert next(find_headings(text))[0] == text.index("# Real")
    assert heads("---\n# comment\n...\n# Real") == [(1, "Real")]


def test_front_matter_that_never_closes_is_not_front_matter():
    assert heads("---\n# Heading\nbody") == [(1, "Heading")]


def test_dashes_after_the_first_line_are_not_front_matter():
    assert heads("text\n---\n# comment\n---\n# H") == [(1, "comment"), (1, "H")]


def test_heading_offsets_point_at_the_line():
    text = "intro\n\n# A\nbody\n   ## B  \nmore\n"
    for offset, level, title in find_headings(text):
        assert text[offset:].lstrip(" ").startswith("#" * level + " ") and title in text[offset:].split("\n")[0]


def test_crlf_text_still_has_headings():
    assert heads("# A\r\ntext\r\n## B\r\nmore") == [(1, "A"), (2, "B")]


# ---------------------------------------------------------------- heading_chunks

SECTIONS = "# A\nintro\n## B\nbody b\n### C\nbody c\n## D\nbody d\n# E\nbody e\n"


def test_each_section_is_a_chunk_with_its_path():
    chunks = heading_chunks(SECTIONS, size=100, overlap=0)
    assert [c.heading for c in chunks] == ["A", "A > B", "A > B > C", "A > D", "E"]
    assert [c.text for c in chunks] == ["# A\nintro", "## B\nbody b", "### C\nbody c", "## D\nbody d", "# E\nbody e"]
    check_chunks(SECTIONS, chunks, 100)


def test_skipped_levels_still_nest():
    assert [c.heading for c in heading_chunks("# A\nx\n### C\ny\n## B\nz", size=50, overlap=0)] == ["A", "A > C", "A > B"]


def test_a_sibling_replaces_the_previous_sibling_in_the_path():
    assert [c.heading for c in heading_chunks("## A\nx\n## B\ny", size=50, overlap=0)] == ["A", "B"]


def test_text_before_the_first_heading_has_no_heading():
    chunks = heading_chunks("intro text\n# A\nbody", size=50, overlap=0)
    assert [(c.heading, c.text) for c in chunks] == [("", "intro text"), ("A", "# A\nbody")]


def test_blank_text_before_the_first_heading_is_not_a_chunk():
    assert [c.heading for c in heading_chunks("\n\n  \n# A\nbody", size=50, overlap=0)] == ["A"]


def test_text_without_headings_is_chunked_like_recursive():
    text = random_text(random.Random(4), 60)
    a, b = heading_chunks(text, size=40, overlap=8), recursive_chunks(text, size=40, overlap=8)
    assert [(c.text, c.start, c.end) for c in a] == [(c.text, c.start, c.end) for c in b]
    assert {c.heading for c in a} == {""}


def test_a_heading_with_no_body_joins_the_next_section():
    chunks = heading_chunks("# A\n## B\nbody", size=50, overlap=0)
    assert [(c.heading, c.text) for c in chunks] == [("A > B", "# A\n## B\nbody")]


def test_only_headings():
    chunks = heading_chunks("# A\n# B\n# C", size=50, overlap=0)
    assert [(c.heading, c.text) for c in chunks] == [("C", "# A\n# B\n# C")]


def test_a_last_heading_with_no_body_stays_alone():
    chunks = heading_chunks("# A\nbody\n## B", size=50, overlap=0)
    assert [(c.heading, c.text) for c in chunks] == [("A", "# A\nbody"), ("A > B", "## B")]


def test_blank_and_empty_text():
    assert heading_chunks("", size=10, overlap=0) == [] and heading_chunks("\n \n", size=10, overlap=0) == []


def test_a_long_section_is_split_and_every_piece_keeps_the_path():
    body = " ".join(f"sentence{n}." for n in range(30))
    text = f"# Top\nshort\n## Long\n{body}\n## After\nend"
    chunks = heading_chunks(text, size=60, overlap=15)
    long = [c for c in chunks if c.heading == "Top > Long"]
    assert len(long) > 3 and long[0].text.startswith("## Long\n")
    assert all(not c.text.startswith("##") for c in long[1:])
    assert [c.heading for c in chunks][0] == "Top" and chunks[-1].heading == "Top > After"
    check_chunks(text, chunks, 60)


def test_overlap_stays_inside_a_section():
    body = " ".join(f"word{n}" for n in range(60))
    text = f"# One\n{body}\n# Two\n{body}\n"
    chunks = heading_chunks(text, size=80, overlap=20)
    for a, b in zip(chunks, chunks[1:]):
        if a.heading != b.heading:
            assert b.start >= a.end
        else:
            assert b.start < a.end  # a split section does overlap
    assert {c.heading for c in chunks} == {"One", "Two"}


def test_small_sections_have_no_overlap_at_all():
    chunks = heading_chunks(SECTIONS, size=100, overlap=40)
    assert summarize(chunks, {"": SECTIONS}).overlap_chars == 0


def test_a_chunk_never_crosses_a_heading():
    for seed in range(60):
        text = random_markdown(random.Random(seed))
        offsets = [o for o, _, _ in find_headings(text)]
        chunks = heading_chunks(text, size=random.Random(seed).choice([40, 90, 300]), overlap=10)
        for c in chunks:
            assert not any(c.start < o < c.end for o in offsets)


def test_code_with_hash_lines_stays_in_its_section():
    text = "# Guide\nIntro.\n\n```bash\n# install it\npip install x\n```\n\n## Next\nmore"
    chunks = heading_chunks(text, size=200, overlap=0)
    assert [c.heading for c in chunks] == ["Guide", "Guide > Next"]
    assert "# install it" in chunks[0].text


def test_front_matter_goes_to_the_text_before_the_first_heading():
    text = "---\ntitle: x\n# comment\n---\n# Real\nbody"
    chunks = heading_chunks(text, size=100, overlap=0)
    assert [(c.heading, c.text) for c in chunks] == [("", "---\ntitle: x\n# comment\n---"), ("Real", "# Real\nbody")]


def test_indexes_run_on_across_sections():
    assert [c.index for c in heading_chunks(SECTIONS, size=100, overlap=0)] == [0, 1, 2, 3, 4]


def test_contextual_text_puts_the_path_in_front():
    chunk = heading_chunks("# A\n## B\nbody", size=50, overlap=0)[0]
    assert chunk.contextual_text == "A > B\n\n# A\n## B\nbody"
    assert Chunk("plain", "s", 0, 0, 5).contextual_text == "plain"


def test_heading_path_separator_in_titles_is_kept_as_written():
    assert heading_chunks("# Q > A\nbody", size=50, overlap=0)[0].heading == "Q > A"


def test_heading_chunks_can_measure_in_words():
    text = "# T\n" + " ".join(f"w{n}" for n in range(40)) + "\n## U\nshort"
    chunks = heading_chunks(text, size=10, overlap=0, length=lambda s: len(s.split()))
    assert all(len(c.text.split()) <= 10 for c in chunks) and len(chunks) > 3


def test_heading_chunks_source():
    assert heading_chunks(SECTIONS, size=100, overlap=0, source="g.md")[0].id == "g.md#0"


# min_size

SMALL = "# T\nx\n## A\nsmall a\n## B\nsmall b\n## C\n" + "c" * 50


def test_min_size_zero_keeps_every_section():
    assert len(heading_chunks(SMALL, size=60, overlap=0)) == 4


def test_min_size_joins_short_sections_up_to_size():
    chunks = heading_chunks(SMALL, size=60, overlap=0, min_size=20)
    assert [(c.heading, c.text) for c in chunks] == [("T", "# T\nx\n## A\nsmall a\n## B\nsmall b"),
                                                     ("T > C", "## C\n" + "c" * 50)]


def test_min_size_does_not_join_past_size():
    chunks = heading_chunks(SMALL, size=20, overlap=0, min_size=15)
    assert [(c.heading, c.text) for c in chunks[:2]] == [("T", "# T\nx\n## A\nsmall a"), ("T > B", "## B\nsmall b")]
    assert all(len(c.text) <= 20 for c in chunks) and all(c.heading == "T > C" for c in chunks[2:]) and len(chunks) > 3


def test_min_size_leaves_a_short_last_section_alone():
    chunks = heading_chunks("# A\n" + "a" * 30 + "\n# B\nb", size=60, overlap=0, min_size=10)
    assert [c.heading for c in chunks] == ["A", "B"]


def test_min_size_heading_is_the_shared_part_of_the_paths():
    chunks = heading_chunks("# X\n## P\np\n# Y\n## Q\nq", size=60, overlap=0, min_size=20)
    assert [(c.heading, c.text) for c in chunks] == [("", "# X\n## P\np\n# Y\n## Q\nq")]


def test_min_size_is_a_strict_limit():
    text = "# A\nx\n# B\ny"  # two sections of 5 characters
    assert [c.heading for c in heading_chunks(text, size=50, overlap=0, min_size=5)] == ["A", "B"]
    assert [(c.heading, c.text) for c in heading_chunks(text, size=50, overlap=0, min_size=6)] == [("", text)]


def test_blank_text_before_the_first_heading_does_not_take_the_heading_away():
    chunks = heading_chunks("\n\n# A\nbody", size=50, overlap=0, min_size=10)
    assert [(c.heading, c.text) for c in chunks] == [("A", "# A\nbody")]


def test_short_text_before_the_first_heading_can_be_joined_to_the_first_section():
    chunks = heading_chunks("intro\n# A\nbody", size=50, overlap=0, min_size=10)
    assert [(c.heading, c.text) for c in chunks] == [("", "intro\n# A\nbody")]


@pytest.mark.parametrize("min_size", [-1, 1.5, "3", None, True])
def test_min_size_validates(min_size):
    with pytest.raises(ValueError, match="min_size"):
        heading_chunks("# A\nx", size=10, overlap=0, min_size=min_size)


@pytest.mark.parametrize("kwargs", [{"size": 0}, {"overlap": 999}])
def test_heading_chunks_validates_size_and_overlap(kwargs):
    with pytest.raises(ValueError):
        heading_chunks("# A\nx", **kwargs)


def test_heading_random_markdown_keeps_the_promises():
    for seed in range(60):
        rng = random.Random(seed)
        text = random_markdown(rng, rng.randint(1, 10))
        size, overlap, min_size = rng.choice([(40, 0, 0), (90, 20, 0), (300, 50, 60), (80, 10, 30)])
        check_chunks(text, heading_chunks(text, size=size, overlap=overlap, min_size=min_size), size, overlap)


def test_heading_without_overlap_loses_and_repeats_nothing():
    for seed in range(30):
        text = random_markdown(random.Random(seed))
        assert squash("".join(c.text for c in heading_chunks(text, size=70, overlap=0))) == squash(text)


# ---------------------------------------------------------------- pipeline and JSONL

def test_chunk_document_passes_the_source_and_options():
    document = Document("one two three four five six", "n.txt")
    chunks = chunk_document(document, "fixed", size=3, overlap=0, unit="words")
    assert [c.text for c in chunks] == ["one two three", "four five six"] and chunks[0].id == "n.txt#0"


def test_chunk_document_default_is_recursive():
    document = Document("a\n\nb", "n.txt")
    assert chunk_document(document, size=1, overlap=0) == recursive_chunks("a\n\nb", size=1, overlap=0, source="n.txt")


def test_chunk_document_unknown_strategy_lists_the_choices():
    with pytest.raises(ValueError, match="fixed, recursive, heading"):
        chunk_document(Document("x", "a"), "semantic")


def test_chunk_document_rejects_an_option_the_strategy_lacks():
    with pytest.raises(TypeError):
        chunk_document(Document("x", "a"), "recursive", unit="words")


def test_chunk_documents_numbers_each_document_from_zero():
    documents = [Document("a b c d", "one"), Document("e f g h", "two")]
    chunks = chunk_documents(documents, "fixed", size=3, overlap=0, unit="words")
    assert [c.id for c in chunks] == ["one#0", "one#1", "two#0", "two#1"]
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunk_documents_empty():
    assert chunk_documents([], "heading") == []


def test_jsonl_round_trip_keeps_every_field():
    text = f"# Caf{E_ACUTE}\nline one\nline \"two\" {SMILE}\n\n## Sub\nmore"
    chunks = chunk_document(Document(text, "d/n.md"), "heading", size=30, overlap=5)
    assert len(chunks) > 1 and from_jsonl(to_jsonl(chunks)) == chunks


def test_jsonl_is_one_json_object_per_line_and_not_ascii_escaped():
    chunks = fixed_chunks(f"caf{E_ACUTE}\nbar", size=20, overlap=0, source="s")
    out = to_jsonl(chunks)
    assert out.endswith("\n") and out.count("\n") == 1 and E_ACUTE in out
    record = json.loads(out)
    assert record == {"id": "s#0", "source": "s", "index": 0, "start": 0, "end": 8, "heading": "",
                      "text": f"caf{E_ACUTE}\nbar"}


def test_jsonl_empty_and_blank_lines():
    assert to_jsonl([]) == "" and from_jsonl("") == [] and from_jsonl("\n  \n") == []
    chunk = Chunk("t", "s", 0, 0, 1)
    assert from_jsonl("\n" + to_jsonl([chunk]) + "\n") == [chunk]


def test_chunk_from_dict_without_heading():
    assert Chunk.from_dict({"text": "t", "source": "s", "index": 2, "start": 3, "end": 4}) == Chunk("t", "s", 2, 3, 4, "")


def test_chunk_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Chunk("t", "s", 0, 0, 1).text = "u"


# ---------------------------------------------------------------- summarize

def test_summarize_nothing():
    stats = summarize([], {})
    assert (stats.count, stats.shortest, stats.longest, stats.mean, stats.overlap_chars, stats.mid_word_edges) == (0, 0, 0, 0.0, 0, 0)


def test_summarize_fixed_windows_exactly():
    chunks = fixed_chunks(ALPHABET, size=10, overlap=3)
    stats = summarize(chunks, {"": ALPHABET})
    assert (stats.count, stats.shortest, stats.longest) == (4, 5, 10)
    assert stats.mean == (10 + 10 + 10 + 5) / 4
    assert stats.overlap_chars == 9  # 3 + 3 + 3
    assert stats.mid_word_edges == 6  # every edge but the very first start and very last end is inside the word


def test_summarize_clean_cuts_have_no_mid_word_edges():
    text = "alpha beta gamma delta"
    stats = summarize(recursive_chunks(text, size=11, overlap=0), {"": text})
    assert stats.mid_word_edges == 0 and stats.count == 2


def test_summarize_does_not_count_overlap_between_documents():
    chunks = [Chunk("a", "one", 0, 0, 5), Chunk("b", "two", 0, 0, 5)]
    assert summarize(chunks, {"one": "aaaaa", "two": "bbbbb"}).overlap_chars == 0


def test_summarize_needs_the_text_of_each_source():
    with pytest.raises(KeyError):
        summarize([Chunk("a", "one", 0, 0, 1)], {})


def test_strategies_compared_on_one_text():
    text = "".join(f"Paragraph {n} has a few words in it, enough to be a real sentence.\n\n" for n in range(30))
    stats = {name: summarize(chunk_document(Document(text, "d"), name, size=100, overlap=20), {"d": text})
             for name in ("fixed", "recursive", "heading")}
    assert stats["fixed"].mid_word_edges > 0 and stats["recursive"].mid_word_edges == 0


# ---------------------------------------------------------------- command line

def write_sample(tmp_path):
    path = tmp_path / "doc.md"
    path.write_text("# Guide\n\n" + "Some words in a sentence. " * 30 + "\n\n## Next\n\nShort part.\n", encoding="utf-8")
    return path


def test_cli_compares_all_strategies(tmp_path, capsys):
    assert main([str(write_sample(tmp_path)), "--size", "120", "--overlap", "20"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].split() == ["Strategy", "Docs", "Chunks", "Shortest", "Mean", "Longest", "Overlap", "Mid-word", "edges"]
    assert [line.split()[0] for line in out[2:]] == ["fixed", "recursive", "heading"]
    assert set(out[1].replace(" ", "")) == {"-"}


def test_cli_single_strategy_and_show(tmp_path, capsys):
    assert main([str(write_sample(tmp_path)), "--strategy", "heading", "--size", "120", "--show", "2"]) == 0
    out = capsys.readouterr().out
    assert "[Guide]" in out and "[Guide > Next]" not in out  # only the first two chunks are shown
    assert out.count("\n-- heading ") == 2 and "fixed" not in out


def test_cli_words_unit_and_min_size_are_accepted(tmp_path, capsys):
    assert main([str(write_sample(tmp_path)), "--unit", "words", "--size", "10", "--overlap", "2", "--min-size", "30"]) == 0
    assert "heading" in capsys.readouterr().out


def test_cli_writes_jsonl_to_a_file(tmp_path, capsys):
    target = tmp_path / "out.jsonl"
    assert main([str(write_sample(tmp_path)), "--strategy", "recursive", "--size", "100", "--jsonl", str(target)]) == 0
    chunks = from_jsonl(target.read_text(encoding="utf-8"))
    assert len(chunks) > 3 and all(len(c.text) <= 100 for c in chunks)
    assert "recursive" in capsys.readouterr().out


def test_cli_jsonl_to_stdout_keeps_stdout_clean(tmp_path, capsys):
    assert main([str(write_sample(tmp_path)), "--strategy", "fixed", "--size", "100", "--jsonl", "-"]) == 0
    captured = capsys.readouterr()
    assert all(json.loads(line)["text"] for line in captured.out.splitlines())
    assert "Strategy" in captured.err and "Strategy" not in captured.out


def test_cli_jsonl_needs_one_strategy(tmp_path, capsys):
    assert main([str(write_sample(tmp_path)), "--jsonl", "-"]) == 2
    assert "--jsonl needs one --strategy" in capsys.readouterr().err


def test_cli_folder_reports_skipped_files(tmp_path, capsys):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "ok.md").write_text("# A\nbody", encoding="utf-8")
    (folder / "bad.txt").write_bytes(b"\xff\xfe")
    assert main([str(folder), "--size", "50", "--overlap", "5"]) == 0
    captured = capsys.readouterr()
    assert "skipped bad.txt" in captured.err and captured.out.split("\n")[2].split()[1] == "1"


@pytest.mark.parametrize("argv, message", [
    (["{missing}"], "cannot read"),
    (["{empty_dir}"], "no readable documents"),
    (["{sample}", "--size", "0"], "size"),
    (["{sample}", "--size", "10", "--overlap", "10"], "overlap"),
])
def test_cli_errors_exit_with_2(tmp_path, capsys, argv, message):
    (tmp_path / "empty_dir").mkdir()
    values = {"missing": tmp_path / "nope.txt", "empty_dir": tmp_path / "empty_dir", "sample": write_sample(tmp_path)}
    assert main([a.format(**values) for a in argv]) == 2
    assert message in capsys.readouterr().err


def test_cli_unsupported_file(tmp_path, capsys):
    path = tmp_path / "x.csv"
    path.write_text("a", encoding="utf-8")
    assert main([str(path)]) == 2 and "unsupported" in capsys.readouterr().err


def test_cli_unknown_strategy_is_an_argparse_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as info:
        main([str(write_sample(tmp_path)), "--strategy", "semantic"])
    assert info.value.code == 2


def test_format_table_aligns_columns():
    table = format_table([("fixed", 1, 10, 5, "20", 30, 4, 2)]).splitlines()
    assert len(table) == 3 and len({len(line) for line in table[:2]}) == 1 and table[2].startswith("fixed")


def subprocess_env():
    import os
    root = str(Path(genai30.__file__).resolve().parent.parent)
    return {**os.environ, "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}


def test_python_dash_m_runs(tmp_path):
    path = write_sample(tmp_path)
    result = subprocess.run([sys.executable, "-m", "genai30.rag", str(path), "--size", "100"], capture_output=True,
                            text=True, env=subprocess_env())
    assert result.returncode == 0 and "recursive" in result.stdout


# ---------------------------------------------------------------- the files themselves

def test_the_package_files_hold_only_ascii():
    folder = Path(loader_module.__file__).parent
    for path in folder.glob("*.py"):
        path.read_bytes().decode("ascii")  # raises on any invisible or non-ASCII character
    Path(__file__).read_bytes().decode("ascii")
