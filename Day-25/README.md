# Day 25: QLoRA config builder with validation

A self-contained snapshot. The config builder extends Day 24's `lora` package, so that package is carried forward and the new modules are applied on top of it. Nothing else is needed: it is standard library only, and nothing here needs `pip install`. The real libraries (`transformers`, `peft`, `trl`) are imported only by `QLoRAConfig.build_objects`.

## What was built

- `src/genai30/lora/config.py`: `Quantization`, `Lora`, `Training` and `QLoRAConfig`, as plain data with strict JSON loading; `bnb_kwargs()`, `peft_kwargs()` and `sft_kwargs()` give the arguments for `BitsAndBytesConfig`, `LoraConfig` and `SFTConfig`; `recommend(gpu, spec)` picks starting settings
- `src/genai30/lora/check.py`: `check` reports every error and warning at once (types, ranges, names, target modules, bf16 on a T4, a scheduler that ignores warmup, whether the job fits the GPU); `summarize` prints the plan
- `src/genai30/lora/config_cli.py`: `python -m genai30.lora.config_cli new | check`, which exits 1 on an error
- `src/genai30/lora/spec.py`, `memory.py`, `__main__.py`: Day 24's calculator, carried forward unchanged
- `tests/test_day25_qlora_config.py`: 153 tests, plus 3 that run only when torch, transformers, peft and trl are installed and 1 that needs a GPU

## How to run

```bash
# from the repository root
pytest Day-25             # 153 passed, 4 skipped without the training libraries
python Day-25/demo.py     # a T4 config, the arguments for the real classes, and the checker catching mistakes
PYTHONPATH=Day-25/src python -m genai30.lora.config_cli new --gpu t4 --shape 8b --out qlora.json
```

## What I learned

- The QLoRA paper gives most of a recipe: NF4 with double quantization, `r=64`, `alpha=16` on all linear layers, learning rate 2e-4, batch 16, max grad norm 0.3, a constant schedule.
- Rank barely matters once every linear layer has an adapter; where the adapters go matters more.
- Version drift causes config bugs (`warmup_ratio` is gone in recent transformers, TRL renamed `max_seq_length`), and a `constant` schedule ignores warmup.
- A T4 has no native bf16, so the same config needs fp16 there. Nothing was trained: the real `BitsAndBytesConfig`, `LoraConfig` and `SFTConfig` accepted the arguments on a CPU machine (transformers 5.27.1, peft 0.22.0, trl 1.20.0), but no model was loaded. transformers 5.27 already warns that `gradient_checkpointing` is deprecated (removed in v6).

More detail: [days/day25_qlora_config/README.md](../days/day25_qlora_config/README.md)
