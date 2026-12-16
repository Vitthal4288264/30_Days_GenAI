# Day 20: Dataset curation (dedupe, length filter, weighted sampling, splits, JSONL export)

**Course link:** Week 6, Day 1 (curating datasets).

## What I built

`src/genai30/curation/` (standard library only). It is named `curation` because `.gitignore` skips every `data/` folder.

- **`length_filter`:** drops records that are too short or too long, measured after collapsing whitespace.
- **`dedupe`:** two texts are copies when they match after Unicode NFKC, case folding and whitespace collapsing. Punctuation is kept, so "3.5" and "35" stay apart. The first copy wins.
- **`weighted_sample`:** sampling without replacement (Efraimidis and Spirakis: the key is `log(u) / weight`, the largest keys win).
- **`balance_weights`:** `group size ** -power`. 0 samples evenly, 1 gives every group the same total weight.
- **`split`:** seeded train / val / test, optionally stratified. Records are dealt one at a time to the split furthest below its share.
- **`curate`:** filter, dedupe, sample, split, plus a `Report` that accounts for every record.
- **`read_jsonl` / `write_jsonl`:** UTF-8 JSONL. A bad line is named, and `NaN` is refused when reading.

## Try it

```bash
pytest tests/test_day20_dataset_curation.py      # 54 tests, all offline
python days/day20_dataset_curation/demo.py       # offline, after pip install -e .
python -m genai30.curation raw.jsonl --out sets/ --by category --sample 1000 --min-chars 20
```

```python
from genai30.curation import curate, read_jsonl, write_jsonl

parts, report = curate(read_jsonl("raw.jsonl"), sample=1000, by="category", power=0.5)
print(report.format())
for name, records in parts.items():
    write_jsonl(f"sets/{name}.jsonl", records)
```

`by` can also be a function, for example `by=lambda r: int(r["price"] // 100)` to balance over price bands.

## What the demo shows

A made-up catalogue: 925 products in four lopsided categories, plus 40 shouted copies and 3 junk rows. 200 records are sampled.

| Category | Before | power 0 | power 0.5 | power 1 |
|---|---:|---:|---:|---:|
| electronics | 64.9% | 65.5% | 52.0% | 36.5% |
| kitchen | 27.0% | 25.5% | 29.5% | 33.5% |
| garden | 6.5% | 7.5% | 13.0% | 22.5% |
| books | 1.6% | 1.5% | 5.5% | 7.5% |

## What I learned

- **Balancing cannot invent data.** At power 1 books reach only 7.5%, because that is all 15 of them out of 200. An equal share for four groups would need 50.
- **Dedupe before splitting.** Otherwise a copy can sit in train and its twin in test, and the score looks better than it is.
- **Rounding each group on its own starves val and test.** A group of 3 at 80/10/10 rounds to 3, 0, 0 every time. Dealing the records across groups gave 72, 9 and 9 for thirty such groups. In 3,000 random trials no group was more than 1.2 records from its exact share.
- **`str.splitlines()` is wrong for JSONL.** It also breaks on U+2028, which a JSON string may hold unescaped. Reading the file line by line does not.

## Limits

- Only exact copies (after normalising) are found. Near-duplicates such as one changed word survive.
- Duplicates that disagree on a label or price are not reported; the first one is kept.
- Everything is held in memory, so this suits thousands to a few million rows, not more.
