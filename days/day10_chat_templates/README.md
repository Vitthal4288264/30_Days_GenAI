# Day 10: Chat templates and special-token explorer

**Course link:** Week 3, Day 3 (tokenizers and chat templates).

## What I built

Three small modules in `src/genai30/hf/`, next to the Day 9 pipelines.

- `templates.py` (148 lines, standard library only): four chat formats written as data (ChatML, Llama 3, Mistral-instruct and Gemma style).
  - `render(messages, fmt)` builds the prompt string, with or without the start of the assistant's reply.
  - `split_specials`, `find_specials` and `explain` take a prompt apart into plain text and control tokens; `guess_formats` says which format wrote a prompt.
- `compare.py` (150 lines): count the tokens of one text under several tokenizers. It has three toy tokenizers (characters, words, UTF-8 bytes), a small byte-pair-encoding trainer, and helpers for real Hugging Face tokenizers.
- `explore.py` (95 lines): the command line, `python -m genai30.hf.explore formats | render | explain | compare`.

Details:

- The formats are simplified from public model documentation. Real checkpoints differ in small ways (whitespace, default system prompts), so `--model` uses a model's own tokenizer and template instead.
- Mistral and Gemma have no system role. Their system text is put in front of the first user message, and their turns must alternate user, assistant, user, and so on. A bad conversation raises `TemplateError` with the reason.
- `render` refuses messages that contain a control token, such as `<|im_end|>` typed by a user. `allow_special_text=True` turns the check off.
- The BPE trainer joins the most frequent neighbouring pair, breaks ties by the smaller pair so a run can be repeated, and stops when no pair occurs twice. A word-start mark (`▁`) counts as a token, so a BPE count can be higher than the character count until merges absorb the marks.
- `transformers` is imported only when a real tokenizer is loaded. It needs no `torch`. Importing the package does not import either one.

89 new tests. 81 are offline and run everywhere. 8 use `transformers`, `tokenizers` and `jinja2` on tiny tokenizers built on disk, and are skipped without them. I ran all 89 with transformers 4.57.6 and 5.26.0.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day10_chat_templates.py
python days/day10_chat_templates/demo.py        # offline: four formats, a refused message, token counts

python -m genai30.hf.explore formats
python -m genai30.hf.explore render --format llama3 --system "Be brief." --user "Hi" --explain
python -m genai30.hf.explore compare "ನಮಸ್ಕಾರ" --bpe-corpus notes.txt --show-tokens

pip install -e .[templates]                     # transformers and jinja2, no torch
python -m genai30.hf.explore render --model <hub id or folder> --user "Hi"
python -m genai30.hf.explore compare "Hello, world!" --model <hub id or folder>
```

In code:

```python
from genai30.hf import explain, render, FORMATS

prompt = render([{"role": "user", "content": "Hi"}], "llama3")
print(explain(prompt, FORMATS["llama3"].specials))
```

I did not run this day against a downloaded Hub model, so I have not compared my four formats with the templates that real checkpoints ship. In the tests, the ChatML and Llama 3 layouts equal Jinja templates that I wrote from the same layout. That checks my renderer against the transformers template engine, not my formats against any real model. A self-contained snapshot lives in [`Day-10/`](../../Day-10/README.md).

## What I learned

- A chat model reads one string. The list of messages is only a convention, and the template that turns it into a string is as much a part of the model as its weights.
- Control tokens are ordinary text until a tokenizer reads them. With default settings, text that spells `<|im_end|>` is encoded as the real token (I checked this with transformers 4.57.6 and 5.26.0). A user message could therefore close its own turn and open a fake system turn, so `render` refuses it.
- Some model families have no system role, so the system prompt is just the start of the first user message.
- Text costs more in some scripts. The Kannada word ನಮಸ್ಕಾರ is 7 characters but 21 UTF-8 bytes. In the demo, a toy BPE trained on a tiny English text found no merges for Kannada or Hindi, so it split them into characters. Real tokenizers are trained on far more text and I did not measure any, but the same idea applies: how many tokens a text costs depends on what the tokenizer was trained on.
