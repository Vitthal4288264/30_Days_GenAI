import math
import sys

import pytest

from genai30.curation import write_jsonl
from genai30.pricing import (BagOfWords, ForestBaseline, MeanBaseline, RidgeBaseline, compare, evaluate,
                             format_table, hit_rate, mae, r2, rmse, synthetic_items, to_xy, tokenize)
from genai30.pricing.__main__ import main

TRUTH = [100, 200, 300]
GUESS = [110, 190, 330]


def split_items(n=300, seed=1, train=0.8):
    items = synthetic_items(n, seed)
    cut = int(n * train)
    return items[:cut], items[cut:]


# metrics

def test_mae_and_rmse_on_a_worked_example():
    assert mae(TRUTH, GUESS) == pytest.approx(50 / 3)
    assert rmse(TRUTH, GUESS) == pytest.approx(math.sqrt(1100 / 3))


def test_rmse_punishes_one_big_miss_more_than_mae_does():
    even, one_big = [10, 10, 10, 10], [0, 0, 0, 40]
    assert mae([0] * 4, even) == mae([0] * 4, one_big) == 10
    assert rmse([0] * 4, one_big) > rmse([0] * 4, even)


def test_r2_worked_example_perfect_and_mean_guess():
    assert r2(TRUTH, GUESS) == pytest.approx(1 - 1100 / 20000)
    assert r2(TRUTH, TRUTH) == 1.0
    assert r2(TRUTH, [200, 200, 200]) == pytest.approx(0.0)


def test_r2_goes_negative_when_worse_than_the_mean():
    assert r2(TRUTH, [300, 200, 100]) < 0


def test_r2_with_constant_prices_is_one_only_when_exact():
    assert r2([5, 5], [5, 5]) == 1.0
    assert r2([5, 5], [4, 6]) == 0.0


def test_hit_rate_counts_a_guess_close_in_dollars_or_in_percent():
    assert hit_rate(TRUTH, GUESS) == 1.0
    assert hit_rate(TRUTH, GUESS, abs_tol=5, rel_tol=0.09) == pytest.approx(1 / 3)  # only the 200 -> 190 miss is under 9%
    assert hit_rate([1000], [1150], abs_tol=40, rel_tol=0.2) == 1.0  # 15% off: fine for a dear item
    assert hit_rate([10], [60], abs_tol=40, rel_tol=0.2) == 0.0  # $50 and 500% off


def test_hit_rate_with_a_zero_price_falls_back_to_dollars():
    assert hit_rate([0, 0], [30, 50]) == 0.5


def test_hit_rate_rejects_negative_tolerances():
    with pytest.raises(ValueError, match="tolerances"):
        hit_rate(TRUTH, GUESS, abs_tol=-1)


@pytest.mark.parametrize("truth, guess, message", [
    ([1, 2], [1], "2 true prices but 1 predictions"),
    ([], [], "nothing to score"),
    ([1, float("nan")], [1, 2], "finite"),
    ([1, 2], [1, float("inf")], "finite"),
])
def test_scores_reject_unusable_input(truth, guess, message):
    for score in (mae, rmse, r2, hit_rate):
        with pytest.raises(ValueError, match=message):
            score(truth, guess)


def test_evaluate_reports_every_score():
    scores = evaluate(TRUTH, GUESS)
    assert set(scores) == {"n", "mae", "rmse", "r2", "hit_rate"}
    assert scores["n"] == 3 and scores["mae"] == mae(TRUTH, GUESS)


# features

def test_tokenize_lowercases_and_splits_on_anything_that_is_not_a_letter_or_digit():
    assert tokenize("USB-C Hub, 3.5mm_jack") == ["usb", "c", "hub", "3", "5mm", "jack"]
    assert tokenize("Café Ünïcode") == ["café", "ünïcode"]
    assert tokenize("  ...  ") == []


def test_bag_of_words_counts_words_and_ignores_unseen_ones():
    bag = BagOfWords().fit(["red mug", "blue mug mug"])
    [row] = bag.transform(["mug mug red green"])
    assert {word: row[i] for word, i in bag.vocabulary.items() if i in row} == {"mug": 2.0, "red": 1.0}


def test_bag_of_words_binary_counts_presence_only():
    bag = BagOfWords(binary=True).fit(["mug mug"])
    assert bag.transform(["mug mug mug"]) == [{0: 1.0}]


def test_vocabulary_ranks_by_document_frequency_then_alphabet():
    bag = BagOfWords().fit(["b a", "c a", "a b"])  # a in 3 texts, b in 2, c in 1
    assert list(bag.vocabulary) == ["a", "b", "c"]
    bag = BagOfWords().fit(["z y", "x"])  # all tie at 1 text
    assert list(bag.vocabulary) == ["x", "y", "z"]


def test_a_word_repeated_in_one_text_counts_once_for_frequency():
    bag = BagOfWords(max_features=1).fit(["spam spam spam spam", "ham", "ham"])
    assert list(bag.vocabulary) == ["ham"]


def test_max_features_and_min_df_trim_the_vocabulary():
    texts = ["a b c", "a b", "a"]
    assert list(BagOfWords(max_features=2).fit(texts).vocabulary) == ["a", "b"]
    assert list(BagOfWords(min_df=2).fit(texts).vocabulary) == ["a", "b"]
    assert list(BagOfWords(max_features=None).fit(texts).vocabulary) == ["a", "b", "c"]


def test_vocabulary_comes_from_training_texts_only():
    bag = BagOfWords().fit(["red mug"])
    assert "gold" not in bag.vocabulary
    assert bag.transform(["gold mug"]) == [{bag.vocabulary["mug"]: 1.0}]


def test_bag_of_words_before_fit_gives_empty_rows():
    assert BagOfWords().transform(["anything"]) == [{}]


@pytest.mark.parametrize("options", [{"min_df": 0}, {"max_features": 0}])
def test_bag_of_words_rejects_bad_options(options):
    with pytest.raises(ValueError):
        BagOfWords(**options)


# mean and median

def test_mean_baseline_predicts_the_training_mean_for_everything():
    model = MeanBaseline().fit(["a", "b", "c"], [10, 20, 60])
    assert model.predict(["x", "y"]) == [30.0, 30.0]


def test_median_baseline_ignores_an_outlier():
    texts, prices = ["a"] * 5, [10, 10, 10, 10, 1000]
    assert MeanBaseline("mean").fit(texts, prices).predict(["z"]) == [208.0]
    assert MeanBaseline("median").fit(texts, prices).predict(["z"]) == [10.0]


def test_predict_accepts_a_generator_and_an_empty_input():
    model = MeanBaseline().fit(["a"], [5])
    assert model.predict(t for t in "abc") == [5.0] * 3
    assert model.predict([]) == []


def test_every_model_refuses_to_predict_before_fit():
    for model in (MeanBaseline(), RidgeBaseline(), ForestBaseline()):
        with pytest.raises(RuntimeError, match="fit"):
            model.predict(["x"])


@pytest.mark.parametrize("model", [MeanBaseline(), RidgeBaseline()])
@pytest.mark.parametrize("texts, prices, message", [
    (["a", "b"], [1], "2 texts but 1 prices"),
    ([], [], "no prices"),
    (["a"], [-1], "not negative"),
    (["a"], [float("nan")], "finite"),
])
def test_fit_rejects_unusable_prices(model, texts, prices, message):
    with pytest.raises(ValueError, match=message):
        model.fit(texts, prices)


def test_mean_baseline_rejects_an_unknown_statistic():
    with pytest.raises(ValueError, match="mean' or 'median"):
        MeanBaseline("mode")


# ridge

def test_ridge_recovers_an_exact_additive_rule():
    texts, prices = ["red", "blue", "red blue"], [10, 20, 30]
    model = RidgeBaseline(alpha=0).fit(texts, prices)
    assert model.predict(texts) == pytest.approx(prices, abs=1e-6)
    assert model.bias == pytest.approx(0, abs=1e-6)
    assert dict(zip(model.words.vocabulary, model.weights)) == pytest.approx({"red": 10, "blue": 20}, abs=1e-6)


def test_ridge_matches_the_closed_form_solution():
    np = pytest.importorskip("numpy")
    items = synthetic_items(60, seed=3)
    texts, prices = [i["text"] for i in items], [i["price"] for i in items]
    model = RidgeBaseline(alpha=2.5, max_features=12).fit(texts, prices)
    rows = model.words.transform(texts)
    X = np.zeros((len(rows), len(model.words.vocabulary) + 1))
    X[:, -1] = 1.0
    for r, row in enumerate(rows):
        for j, x in row.items():
            X[r, j] = x
    penalty = np.diag([2.5] * len(model.words.vocabulary) + [0.0])
    expected = np.linalg.solve(X.T @ X + penalty, X.T @ np.array(prices))
    assert [*model.weights, model.bias] == pytest.approx(list(expected), rel=1e-6, abs=1e-6)


def test_a_bigger_alpha_shrinks_the_weights():
    items = synthetic_items(80, seed=2)
    texts, prices = [i["text"] for i in items], [i["price"] for i in items]
    small = RidgeBaseline(alpha=0.01).fit(texts, prices)
    large = RidgeBaseline(alpha=100).fit(texts, prices)
    assert sum(map(abs, large.weights)) < sum(map(abs, small.weights))


def test_the_bias_is_not_shrunk_so_a_huge_alpha_falls_back_to_the_mean_price():
    texts, prices = ["a b", "c", "a", "d e"], [100, 100, 100, 100]
    model = RidgeBaseline(alpha=1000).fit(texts, prices)
    assert model.predict(["a", "z"]) == pytest.approx([100, 100], abs=0.5)


def test_a_text_with_no_known_words_gets_the_bias():
    model = RidgeBaseline(alpha=0).fit(["red", "blue"], [10, 20])
    assert model.predict(["green"]) == [pytest.approx(model.bias)]


def test_with_no_words_at_all_ridge_predicts_the_mean():
    model = RidgeBaseline().fit(["...", "!!"], [10, 30])
    assert model.predict(["x"]) == [pytest.approx(20)]


def test_predictions_are_never_negative():
    model = RidgeBaseline(alpha=0).fit(["cheap", "dear", "cheap dear"], [1, 100, 99])
    model.weights = [-500.0] * len(model.weights)
    assert min(model.predict(["cheap", "dear"])) == 0.0


def test_log_target_fits_multiplying_prices_much_better():
    train, test = split_items()
    plain, logged = RidgeBaseline(), RidgeBaseline(log_target=True)
    scores = {name: row for name, row in zip(("plain", "log"), compare({"plain": plain, "log": logged}, train, test))}
    assert scores["log"]["mae"] < scores["plain"]["mae"] / 2
    assert min(logged.predict([i["text"] for i in test])) >= 0


def test_log_target_handles_a_huge_guess_without_overflow():
    model = RidgeBaseline(log_target=True).fit(["a", "b"], [1, 2])
    model.bias = 1e6
    assert math.isfinite(model.predict(["a"])[0])


def test_ridge_is_reproducible_and_does_not_change_its_inputs():
    texts, prices = ["a b", "b c", "c"], [3.0, 5.0, 4.0]
    first = RidgeBaseline().fit(texts, prices).predict(texts)
    assert RidgeBaseline().fit(texts, prices).predict(texts) == first
    assert texts == ["a b", "b c", "c"] and prices == [3.0, 5.0, 4.0]


def test_top_words_lists_the_biggest_pushes_each_way():
    model = RidgeBaseline(alpha=0).fit(["red", "blue", "red blue"], [10, 20, 30])
    up, down = model.top_words(1)
    assert up[0][0] == "blue" and down[0][0] == "red"
    with pytest.raises(RuntimeError):
        RidgeBaseline().top_words()


def test_ridge_rejects_a_bad_alpha():
    for alpha in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha"):
            RidgeBaseline(alpha=alpha)


def test_ridge_beats_the_mean_on_unseen_items():
    train, test = split_items()
    rows = {row["model"]: row for row in compare({"mean": MeanBaseline(), "ridge": RidgeBaseline()}, train, test)}
    assert rows["ridge"]["mae"] < rows["mean"]["mae"] / 2
    assert rows["ridge"]["r2"] > 0.5 > rows["mean"]["r2"]


# forest

def test_forest_beats_the_mean_and_is_reproducible():
    pytest.importorskip("sklearn")
    train, test = split_items(200)
    first = ForestBaseline(n_trees=20, seed=4)
    rows = {row["model"]: row for row in compare({"mean": MeanBaseline(), "forest": first}, train, test)}
    assert rows["forest"]["mae"] < rows["mean"]["mae"] / 2
    texts = [i["text"] for i in test]
    again = ForestBaseline(n_trees=20, seed=4).fit(*to_xy(train))
    assert again.predict(texts) == first.predict(texts)


def test_forest_log_target_and_options_are_passed_through():
    pytest.importorskip("sklearn")
    train, test = split_items(120)
    model = ForestBaseline(n_trees=5, log_target=True, max_depth=3).fit(*to_xy(train))
    assert model.forest.max_depth == 3 and model.forest.n_estimators == 5
    assert min(model.predict([i["text"] for i in test])) >= 0


def test_forest_rejects_training_texts_with_no_words():
    pytest.importorskip("sklearn")
    with pytest.raises(ValueError, match="no words"):
        ForestBaseline(n_trees=2).fit(["...", "!!"], [1, 2])


def test_forest_explains_how_to_install_scikit_learn_when_it_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn.ensemble", None)
    with pytest.raises(ImportError, match=r"pip install -e \.\[ml\]"):
        ForestBaseline().fit(["a"], [1])


# compare and the command line

def test_to_xy_names_the_first_bad_record():
    assert to_xy([{"text": "a", "price": 3}, {"text": "b", "price": 4.5}]) == (["a", "b"], [3.0, 4.5])
    with pytest.raises(ValueError, match="record 2: 'price'"):
        to_xy([{"text": "a", "price": 3}, {"text": "b"}])
    with pytest.raises(ValueError, match="record 1: 'text'"):
        to_xy([{"text": 5, "price": 3}])
    for bad in (True, "9", -1, float("nan")):
        with pytest.raises(ValueError, match="'price'"):
            to_xy([{"text": "a", "price": bad}])


def test_to_xy_reads_other_field_names():
    assert to_xy([{"title": "a", "usd": 2}], "title", "usd") == (["a"], [2.0])


def test_compare_gives_one_row_per_model_in_order_and_never_shows_the_test_set_to_fit():
    seen = []

    class Spy(MeanBaseline):
        def fit(self, texts, prices):
            seen.append(list(texts))
            return super().fit(texts, prices)

    train = [{"text": "a", "price": 10}, {"text": "b", "price": 30}]
    test = [{"text": "c", "price": 20}]
    rows = compare({"spy": Spy(), "median": MeanBaseline("median")}, train, test)
    assert [row["model"] for row in rows] == ["spy", "median"]
    assert seen == [["a", "b"]]
    assert rows[0]["mae"] == 0 and rows[0]["n"] == 1


def test_format_table_has_a_header_and_a_line_per_model():
    rows = compare({"mean": MeanBaseline()}, [{"text": "a", "price": 10}], [{"text": "b", "price": 25}])
    lines = format_table(rows).splitlines()
    assert lines[0].split() == ["model", "MAE", "RMSE", "R2", "hit", "rate"]
    assert lines[1].split()[:3] == ["mean", "15.00", "15.00"]


def test_synthetic_items_are_reproducible_and_priced_by_their_words():
    assert synthetic_items(20, seed=5) == synthetic_items(20, seed=5)
    assert synthetic_items(20, seed=5) != synthetic_items(20, seed=6)
    items = synthetic_items(200, seed=0, noise=0.0)
    cheapest, dearest = min(items, key=lambda i: i["price"]), max(items, key=lambda i: i["price"])
    assert "budget" in cheapest["text"] and "premium" in dearest["text"]
    assert all(i["price"] > 0 for i in items)


def write_items(tmp_path, items):
    path = tmp_path / "items.jsonl"
    write_jsonl(path, items)
    return str(path)


def test_cli_prints_a_comparison_table(tmp_path, capsys):
    path = write_items(tmp_path, synthetic_items(120, seed=7))
    assert main([path, "--log", "--max-features", "50"]) == 0
    out = capsys.readouterr().out
    assert "train 96 records, test 24 records" in out
    assert [line.split()[0] for line in out.splitlines()[2:]] == ["mean", "median", "ridge"]


def test_cli_can_add_the_forest(tmp_path, capsys):
    pytest.importorskip("sklearn")
    path = write_items(tmp_path, synthetic_items(80, seed=7))
    assert main([path, "--forest", "--trees", "5"]) == 0
    assert capsys.readouterr().out.splitlines()[-1].startswith("forest")


def test_cli_reads_other_field_names(tmp_path, capsys):
    items = [{"title": i["text"], "usd": i["price"]} for i in synthetic_items(50, seed=1)]
    assert main([write_items(tmp_path, items), "--text-field", "title", "--price-field", "usd"]) == 0
    assert "ridge" in capsys.readouterr().out


@pytest.mark.parametrize("make_args, message", [
    (lambda tmp: [str(tmp / "missing.jsonl")], "failed"),
    (lambda tmp: [write_items(tmp, [{"text": "a", "price": -3}] * 10)], "price"),
    (lambda tmp: [write_items(tmp, synthetic_items(20)), "--test-share", "1.5"], "--test-share"),
])
def test_cli_reports_errors_and_returns_1(tmp_path, capsys, make_args, message):
    assert main(make_args(tmp_path)) == 1
    assert message in capsys.readouterr().err


def test_cli_explains_a_missing_scikit_learn(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn.ensemble", None)
    assert main([write_items(tmp_path, synthetic_items(30)), "--forest"]) == 1
    assert "scikit-learn" in capsys.readouterr().err
