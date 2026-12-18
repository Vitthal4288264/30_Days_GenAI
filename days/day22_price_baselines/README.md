# Day 22: Price-prediction baselines

**Course link:** Week 6, Day 3 (traditional machine learning baselines).

## What I built

`src/genai30/pricing/`. The mean baseline, the bag-of-words features, the ridge model and the scores are standard library only. The random forest imports scikit-learn only when it is used.

- **`MeanBaseline`:** guesses one number for every item, the mean price or the median. Every other model has to beat it.
- **`BagOfWords`:** a vocabulary learned from the training texts only, ranked by how many texts hold each word.
- **`RidgeBaseline`:** linear regression on word counts with an L2 penalty, solved by conjugate gradient on sparse rows (no matrix library). The bias is not penalised. `log_target=True` fits `log(1 + price)`.
- **`ForestBaseline`:** a random forest on the same counts (`pip install -e .[ml]`).
- **`mae`, `rmse`, `r2`, `hit_rate`, `evaluate`:** `hit_rate` is the share of guesses within $40 or within 20% of the price, whichever is easier to meet.
- **`compare` and `format_table`:** fit every model on one train set and score all of them on one test set.
- **`synthetic_items`:** made-up products with a known pricing rule, so a score can be checked without a dataset.

## Try it

```bash
pytest tests/test_day22_price_baselines.py      # 65 tests, all offline (5 skip without numpy and scikit-learn)
python days/day22_price_baselines/demo.py       # offline, after pip install -e .
python -m genai30.pricing items.jsonl --log --forest
```

`items.jsonl` holds one object per line with a text and a price, such as `{"text": "premium laptop black", "price": 1259.0}`. It splits 80/20 with Day 20's `split`, fits on the 80 and prints a table for the 20.

## What I learned

- **Beat the mean first.** A model with an R² near 0 on the test set has learned nothing, however it was built. R² can go below 0 on a test set when its mean differs from the training mean.
- **Fit on the training texts only.** The vocabulary comes from the training set, so a word that appears only in a test item cannot leak in.
- **Penalise the weights, not the bias.** A ridge penalty on the bias would pull every price toward 0.
- **Match the model to how prices behave.** On the made-up data the price is a product of terms (item, tier, features). Adding word weights fitted that badly (MAE 126.50 in the demo), while fitting `log(1 + price)` turned the product into a sum and cut MAE to 27.44. The forest reached 28.69 without a log, because trees can learn interactions. This data was built to multiply, so it shows why the log helps, not that it helps on real prices.
- **One score is not enough.** MAE is in dollars, `hit_rate` is in percent of items, and RMSE shows whether a few big misses are hiding in a good MAE.

## Limits

- The numbers above come from made-up products with 8% noise (seed 1). Nothing was run on a real price dataset.
- Word counts ignore word order. "Not waterproof" and "waterproof" look alike to every model here.
- The tokenizer splits `3.5mm` into `3` and `5mm`.
- The pure Python ridge solver is fine for thousands of items and a few thousand words, and slow beyond that. Use scikit-learn's `Ridge` for larger data.
- The forest is fitted with default scikit-learn settings apart from the tree count and the seed. Nothing was tuned.
