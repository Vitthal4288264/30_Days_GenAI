# Day 27: Fine-tune evaluation: cross-entropy, perplexity and a base-versus-tuned report

A self-contained snapshot. The evaluation builds on Day 26's `lora` package, so that package is carried forward with the two new modules applied on top, together with the pieces it reads data and loads models with: Day 23's chat-JSONL validator (`finetune`) and Day 3's token counter (`llm`). Nothing needs `pip install` to run the demo's first half or the offline tests. torch, transformers and peft are imported only when a model is scored.

## What was built

- `src/genai30/lora/loss.py`: `log_softmax`, `cross_entropy`, `perplexity`, `bits_per_token`, `score` (pools tokens across examples), and `compare_logprobs`, which returns a `Comparison` with per-example differences, wins, losses and ties, a standard error, a verdict and a printable report. Standard library only.
- `src/genai30/lora/evaluate.py`: `reply_logprobs` (the log-probability of each token of the last assistant message, given the rest as the prompt), `hf_scorers` (one loaded model, with the adapter on for the tuned side and switched off for the base side), `compare_models`, `leaked`, and `python -m genai30.lora.evaluate`.
- `src/genai30/lora/__init__.py`: exports the `loss` names. `evaluate` is not imported there, so `python -m genai30.lora.evaluate` runs once.
- `src/genai30/lora/*` (the rest), `finetune/`, `llm/`: Day 26's code, carried forward unchanged.
- `tests/test_day26_sft_script.py` and `tests/test_day27_finetune_eval.py`: Day 26's 80 tests and Day 27's 64. Day 27's has 52 offline; the other 12 skip themselves unless torch, transformers, peft and tokenizers are installed (4 also need trl and datasets), and run on the CPU.

## How to run

```bash
# from the repository root
pytest Day-27               # 142 passed, 2 skipped with the real libraries; 117 passed, 27 skipped with only pytest installed
python Day-27/demo.py       # what the numbers mean, a report from made-up scores, a leak check
python Day-27/demo.py --train    # after pip install torch transformers peft trl datasets: trains a tiny random model on the CPU, then scores base and tuned
PYTHONPATH=Day-27/src python -m genai30.lora.evaluate --data heldout.jsonl --adapter outputs/qlora/adapter --config qlora.json
```

## What I learned

- A model that knows nothing about a vocabulary of V tokens has perplexity V. The random base scored 281 against a vocabulary of 295, and 199 once tuned.
- TRL's `eval_loss` averages per batch: with batches of one it is the mean of the examples' losses, and with the whole set in one batch it is the token-pooled loss. Both matched this code to four decimals (TRL 1.20.0).
- The loss in a training log covers every token, prompts included, so it is not comparable with the loss on held-out replies.
- With the adapter switched off the model is the base model exactly (largest difference 0.0), so one loaded copy serves both sides.
- Not run on a GPU, on Colab, with 4-bit loading or with a real model; a random 37,000-weight Llama on a CPU proves the plumbing, not that fine-tuning works.

More detail and the limits: [days/day27_finetune_eval/README.md](../days/day27_finetune_eval/README.md)
