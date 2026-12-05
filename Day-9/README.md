# Day 9: Hugging Face pipelines CLI

A self-contained snapshot. This is a new, independent feature that does not build on the Day 8 code, so nothing is carried forward: the folder holds only the Day 9 package, its tests and its demo.

## What was built

- `src/genai30/hf/pipelines.py` (137 lines): load a model, run sentiment analysis or named entity recognition, and the command line
- `src/genai30/hf/qa.py` (95 lines): extractive question answering with overlapping windows, since transformers 5 has no `question-answering` pipeline
- `src/genai30/hf/__main__.py`: `python -m genai30.hf`
- `torch` and `transformers` are imported only when a model is loaded; no model name is written in the code

## How to run

```bash
# from the repository root
pytest Day-9          # 48 tests, all offline; 4 of them need torch and transformers and are skipped without
python Day-9/demo.py  # offline demo with fake models

# real models (a large install, and the first run downloads the model)
pip install -e .[hf]
python Day-9/demo.py --real
cd Day-9/src && python -m genai30.hf sentiment "I love this"
```

## What I learned

- A pipeline is a tokenizer, a model and post-processing; writing the question answering part shows how.
- Character offsets turn token positions back into exact quotes.
- Import heavy libraries late, so everything else stays fast and testable.

More detail: [days/day09_hf_pipelines/README.md](../days/day09_hf_pipelines/README.md)
