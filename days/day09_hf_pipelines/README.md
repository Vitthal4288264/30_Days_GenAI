# Day 9: Hugging Face pipelines CLI

**Course link:** Week 3, Day 2 (Hugging Face pipelines).

## What I built

A small package, `src/genai30/hf/`, that runs three tasks on local models from the command line.

- `pipelines.py` (137 lines): `load(task, model)`, `analyze_sentiment`, `find_entities` and the CLI.
- `qa.py` (95 lines): extractive question answering. Transformers 5 dropped the `question-answering` pipeline, so this loads `AutoModelForQuestionAnswering` itself, reads a long context in overlapping windows, picks the best start/end span (`best_span`, pure Python) and quotes it from the context.
- `__main__.py`: makes `python -m genai30.hf` work.

Details:

- `torch` and `transformers` are imported only when a model is loaded. Importing the package and `--help` work without them, and a missing library produces an install hint.
- No model name is written in the code. `--model` wins, then `HF_SENTIMENT_MODEL`, `HF_NER_MODEL` or `HF_QA_MODEL`. Sentiment and NER otherwise fall back to the transformers default; question answering has none, so it asks for a name.
- The input is checked before a model is loaded, so an empty text or a wrong file path never starts a download.
- Entities and answers are quoted from your text using character offsets, and NER merges word pieces into whole words (`aggregation_strategy="first"`).

48 new tests. 44 use fake runners and run everywhere. 4 run the real libraries on tiny, randomly initialised BERT models built on disk, and are skipped when `torch` and `transformers` are not installed.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day09_hf_pipelines.py
python days/day09_hf_pipelines/demo.py          # offline, fake models

pip install -e .[hf]                            # torch and transformers: a large download
python -m genai30.hf sentiment "I love this" "This is awful"
python -m genai30.hf ner "Ada Lovelace met Charles Babbage in London."
python -m genai30.hf qa "Where did they meet?" --context "Ada Lovelace met Charles Babbage in London." \
    --model distilbert/distilbert-base-cased-distilled-squad
```

Add `--json` for machine-readable output, `--min-score 0.8` to hide weak results, or pass `-` to read text from stdin.

In code:

```python
from genai30.hf import find_entities, load

for entity in find_entities(load("ner"), "Ada Lovelace met Charles Babbage in London."):
    print(entity.label, entity.text, round(entity.score, 3))
```

I ran the real-library tests with transformers 4.57.6 and 5.26.0. I did not run this day against downloaded Hub models, so I have not checked the quality of any model's answers. A self-contained snapshot lives in [`Day-9/`](../../Day-9/README.md).

## What I learned

- A pipeline is a tokenizer, a model and post-processing behind one call. Writing the post-processing for question answering shows what the other two hide.
- Library conveniences can disappear between major versions, so it helps to know the lower-level calls.
- Token positions must be mapped back to character offsets to quote the source exactly.
- A long context needs overlapping windows, or an answer on a boundary is lost.
- A QA score is a probability over one window, not proof of being right. This kind of model always picks some span, even when the context does not contain the answer.
