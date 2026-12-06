# Day 10: Chat templates and special-token explorer

A self-contained snapshot. It builds on the Day 9 `hf` package (it reuses `HFError`, `require` and the lazy-import approach), so the Day 9 code and tests are carried forward, plus three new modules. Nothing here needs `pip install`.

## What was built

- `src/genai30/hf/templates.py` (148 lines, standard library only): ChatML, Llama 3, Mistral-instruct and Gemma style formats as data; `render`, message checks, `split_specials`, `explain`, `guess_formats`
- `src/genai30/hf/compare.py` (150 lines): toy tokenizers (characters, words, UTF-8 bytes), a small BPE trainer, a comparison table, and lazy helpers for real Hugging Face tokenizers
- `src/genai30/hf/explore.py` (95 lines): `python -m genai30.hf.explore formats | render | explain | compare`
- `src/genai30/hf/__init__.py` also exports the new names
- `render` refuses messages that contain a control token, because a tokenizer may read the text as the real token

## How to run

```bash
# from the repository root
pytest Day-10          # 137 tests: 48 carried forward from Day 9, 89 new; skips need torch (Day 9) or transformers (Day 10)

python Day-10/demo.py  # offline demo: four formats, a refused message, token counts in three scripts
cd Day-10/src && python -m genai30.hf.explore render --format llama3 --user "Hi" --explain

# a real model's own tokenizer and template (no torch needed)
pip install -e .[templates]
python Day-10/demo.py --real <hub id or folder>
```

## What I learned

- A chat model reads one string, and the template that builds it is part of the model.
- Control tokens are plain text until a tokenizer reads them, so user text must not be allowed to spell them.
- Token counts depend on what the tokenizer was trained on; a UTF-8 byte view makes non-English text look much longer.

More detail: [days/day10_chat_templates/README.md](../days/day10_chat_templates/README.md)
