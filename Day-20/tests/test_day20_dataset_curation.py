import json
from collections import Counter

import pytest

from genai30.curation import (SPLITS, balance_weights, curate, dedupe, fingerprint, group_of, length_filter,
                              read_jsonl, split, squash, weighted_sample, write_jsonl)
from genai30.curation.__main__ import main


def rows(*texts, **extra):
    return [{"text": text, **extra} for text in texts]


def grouped(**sizes):
    return [{"text": f"{name} item {i}", "category": name} for name, size in sizes.items() for i in range(size)]


def texts(records):
    return [record["text"] for record in records]


# cleaning

def test_squash_collapses_all_whitespace():
    assert squash("  a \n\t b  ") == "a b"


def test_fingerprint_ignores_case_spacing_and_unicode_form():
    fullwidth = chr(0xFF21) + chr(0xFF22)  # full-width "AB"
    assert fingerprint("  Hello\nWORLD ") == fingerprint("hello world")
    assert fingerprint(fullwidth) == "ab"


def test_fingerprint_keeps_punctuation_so_numbers_stay_apart():
    assert fingerprint("size 3.5") != fingerprint("size 35")


def test_dedupe_keeps_the_first_copy():
    records = [{"text": "Red Mug", "id": 1}, {"text": "red  mug ", "id": 2}, {"text": "blue mug", "id": 3}]
    kept, copies = dedupe(records)
    assert [r["id"] for r in kept] == [1, 3]
    assert [r["id"] for r in copies] == [2]


def test_length_filter_sorts_into_three():
    kept, short, long = length_filter(rows("ab", "abcd", "abcdefgh"), min_chars=3, max_chars=5)
    assert (texts(kept), texts(short), texts(long)) == (["abcd"], ["ab"], ["abcdefgh"])


def test_length_filter_bounds_are_inclusive_and_padding_does_not_count():
    kept, short, long = length_filter(rows("  abc    ", "abcde"), min_chars=3, max_chars=5)
    assert len(kept) == 2 and not short and not long


def test_length_filter_rejects_crossed_bounds():
    with pytest.raises(ValueError):
        length_filter(rows("a"), min_chars=5, max_chars=4)


# sampling

def test_group_of_takes_a_field_or_a_function():
    assert group_of("category")({"category": 3}) == "3"
    assert group_of("category")({}) == "(none)"
    assert group_of(lambda r: r["price"] // 50)({"price": 120}) == 2


def test_balance_weights_powers():
    records = grouped(big=4, small=1)
    assert balance_weights(records, "category", power=0) == [1, 1, 1, 1, 1]
    assert balance_weights(records, "category", power=1) == [0.25, 0.25, 0.25, 0.25, 1.0]
    assert balance_weights(records, "category", power=0.5)[0] == pytest.approx(0.5)


def test_sample_size_order_and_no_repeats():
    records = rows(*map(str, range(50)))
    picked = weighted_sample(records, 20, seed=1)
    numbers = [int(t) for t in texts(picked)]
    assert len(numbers) == 20
    assert numbers == sorted(set(numbers))


def test_sample_is_repeatable_and_depends_on_the_seed():
    records = rows(*map(str, range(50)))
    assert weighted_sample(records, 10, seed=3) == weighted_sample(records, 10, seed=3)
    assert weighted_sample(records, 10, seed=3) != weighted_sample(records, 10, seed=4)


def test_sample_never_picks_weight_zero():
    records = rows("a", "b", "c")
    assert texts(weighted_sample(records, 3, [1, 0, 1])) == ["a", "c"]


def test_sample_asking_for_more_than_there_is_returns_all():
    records = rows("a", "b")
    assert weighted_sample(records, 10) == records
    assert weighted_sample(records, 0) == []


def test_sample_follows_the_weights():
    records = rows("heavy", "light")
    picks = Counter(weighted_sample(records, 1, [9, 1], seed=s)[0]["text"] for s in range(2000))
    assert 0.87 < picks["heavy"] / 2000 < 0.93


@pytest.mark.parametrize("n, weights", [(-1, None), (1, [1]), (1, [1, -1]), (1, [1, float("nan")]),
                                        (1, [1, float("inf")])])
def test_sample_rejects_bad_input(n, weights):
    with pytest.raises(ValueError):
        weighted_sample(rows("a", "b"), n, weights)


@pytest.mark.parametrize("power", [-1, float("nan"), float("inf")])
def test_balance_weights_rejects_bad_power(power):
    with pytest.raises(ValueError):
        balance_weights(grouped(a=2), "category", power)


def test_balancing_lifts_the_rare_group():
    records = grouped(common=950, rare=50)

    def rare_share(power):
        picked = weighted_sample(records, 100, balance_weights(records, "category", power), seed=2)
        return sum(r["category"] == "rare" for r in picked) / 100

    assert rare_share(0) < 0.15
    assert rare_share(1) > 0.3


# splitting

def test_split_sizes():
    parts = split(rows(*map(str, range(100))))
    assert {name: len(part) for name, part in parts.items()} == {"train": 80, "val": 10, "test": 10}


def test_split_loses_and_repeats_nothing_and_leaves_the_input_alone():
    records = rows(*map(str, range(37)))
    original = list(records)
    parts = split(records, seed=5)
    assert sorted(sum((texts(p) for p in parts.values()), [])) == sorted(texts(records))
    assert records == original


def test_split_is_repeatable_and_shuffled():
    records = rows(*map(str, range(100)))
    assert split(records, seed=1) == split(records, seed=1)
    assert split(records, seed=1) != split(records, seed=2)
    assert texts(split(records, seed=1)["train"]) != texts(records)[:80]


@pytest.mark.parametrize("fractions", [(0.8, 0.1, 0.1), (0.7, 0.2, 0.1), (0.5, 0.25, 0.25), (0.9, 0.05, 0.05)])
def test_split_totals_stay_within_one_of_exact(fractions):
    named = dict(zip(SPLITS, fractions))
    for n in range(0, 120):
        parts = split(rows(*map(str, range(n))), named)
        assert all(abs(len(parts[name]) - share * n) < 1 + 1e-9 for name, share in named.items())


def test_split_with_a_zero_share_gets_nothing():
    parts = split(rows(*map(str, range(33))), {"train": 0.9, "val": 0.0, "test": 0.1})
    assert parts["val"] == []


def test_stratified_split_gives_each_group_its_share():
    parts = split(grouped(a=200, b=50, c=10), by="category")
    test = Counter(r["category"] for r in parts["test"])
    assert abs(test["a"] - 20) <= 1 and abs(test["b"] - 5) <= 1 and abs(test["c"] - 1) <= 1


def test_many_small_groups_still_reach_val_and_test():
    # Rounding each group of 3 on its own would give train all three records, every time.
    records = grouped(**{f"g{i:02d}": 3 for i in range(30)})
    parts = split(records, by="category")
    assert [len(parts[name]) for name in SPLITS] == [72, 9, 9]


@pytest.mark.parametrize("fractions", [{"train": 0.8, "test": 0.3}, {"train": 1.2, "test": -0.2},
                                       {"train": float("nan"), "test": 0.5}])
def test_split_rejects_bad_fractions(fractions):
    with pytest.raises(ValueError):
        split(rows("a"), fractions)


# the chain

def messy():
    good = grouped(tools=40, books=10)
    return good + [{"text": "TOOLS   item 0", "category": "tools"}, {"text": "x", "category": "tools"},
                   {"text": "y" * 500, "category": "books"}, {"text": None}, {"category": "books"}]


def test_curate_accounts_for_every_record():
    parts, report = curate(messy(), min_chars=3, max_chars=100, sample=30, by="category")
    assert (report.loaded, report.invalid, report.too_short, report.too_long, report.duplicates) == (55, 2, 1, 1, 1)
    assert report.not_sampled == 20
    removed = report.invalid + report.too_short + report.too_long + report.duplicates + report.not_sampled
    assert removed + sum(report.splits.values()) == report.loaded
    assert report.splits == {name: len(part) for name, part in parts.items()}


def test_curate_leaks_no_duplicate_across_splits():
    records = rows(*[f"Item {i % 40}" for i in range(200)], *[f"ITEM  {i}" for i in range(40)])
    parts, _ = curate(records)
    marks = [fingerprint(r["text"]) for part in parts.values() for r in part]
    assert len(marks) == len(set(marks)) == 40


def test_report_shows_group_shares():
    _, report = curate(grouped(tools=90, books=10), sample=20, by="category")
    assert report.before == {"tools": 90, "books": 10}
    assert sum(report.after.values()) == 20
    assert "books: 10.0% ->" in report.format()


def test_report_without_groups_and_with_nothing():
    parts, report = curate([])
    assert not any(parts.values()) and "share" not in report.format()


def test_curate_takes_another_text_field():
    parts, report = curate([{"title": "one"}, {"title": "One "}], text_field="title")
    assert report.duplicates == 1 and sum(report.splits.values()) == 1


# files

def test_jsonl_round_trip_keeps_unicode_and_line_separators(tmp_path):
    records = [{"text": "caf" + chr(0xE9) + chr(0x2028) + "next", "price": 4.5}, {"text": "two\nlines"}]
    write_jsonl(tmp_path / "deep" / "a.jsonl", records)
    assert read_jsonl(tmp_path / "deep" / "a.jsonl") == records
    assert (tmp_path / "deep" / "a.jsonl").read_bytes().count(b"\n") == 2


def test_read_jsonl_skips_blank_lines_and_a_byte_order_mark(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'\xef\xbb\xbf{"text": "a"}\r\n\r\n{"text": "b"}\r\n')
    assert texts(read_jsonl(path)) == ["a", "b"]


@pytest.mark.parametrize("line, reason", [("{oops", "not JSON"), ("[1, 2]", "not a JSON object"),
                                          ('{"price": NaN}', "not JSON")])
def test_read_jsonl_names_the_bad_line(tmp_path, line, reason):
    path = tmp_path / "a.jsonl"
    path.write_text('{"text": "a"}\n' + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"line 2: {reason}"):
        read_jsonl(path)


def test_write_jsonl_refuses_nan_without_touching_the_file(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text("old\n", encoding="utf-8")
    with pytest.raises(ValueError):
        write_jsonl(path, [{"price": 1.0}, {"price": float("nan")}])
    assert path.read_text(encoding="utf-8") == "old\n"


def test_cli_writes_the_three_splits(tmp_path, capsys):
    raw = tmp_path / "raw.jsonl"
    write_jsonl(raw, grouped(tools=40, books=10))
    assert main([str(raw), "--out", str(tmp_path / "sets"), "--by", "category", "--sample", "30"]) == 0
    sizes = {name: len(read_jsonl(tmp_path / "sets" / f"{name}.jsonl")) for name in SPLITS}
    assert sizes == {"train": 24, "val": 3, "test": 3}
    assert "not sampled      20" in capsys.readouterr().out


def test_cli_without_out_only_reports(tmp_path, capsys):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"text": "hello"}) + "\n", encoding="utf-8")
    assert main([str(raw)]) == 0
    assert list(tmp_path.iterdir()) == [raw]
    assert "loaded" in capsys.readouterr().out


def test_cli_will_not_overwrite_its_input(tmp_path, capsys):
    raw = tmp_path / "train.jsonl"
    write_jsonl(raw, rows("a", "b"))
    before = raw.read_bytes()
    assert main([str(raw), "--out", str(tmp_path)]) == 1
    assert raw.read_bytes() == before
    assert "overwrite" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--split", "0.5", "0.5", "0.5"], ["--sample", "-1"], ["--min-chars", "9",
                                                                                        "--max-chars", "1"]])
def test_cli_reports_bad_arguments(tmp_path, capsys, extra):
    raw = tmp_path / "raw.jsonl"
    write_jsonl(raw, rows("a"))
    assert main([str(raw), *extra]) == 1
    assert capsys.readouterr().err.startswith("failed: ")


def test_cli_reports_a_missing_file(tmp_path, capsys):
    assert main([str(tmp_path / "nope.jsonl")]) == 1
    assert "failed" in capsys.readouterr().err
