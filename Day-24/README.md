# Day 24: LoRA and QLoRA calculator

A self-contained snapshot. The calculator is a new, independent feature, so unlike earlier days nothing is carried forward: this folder holds only Day 24's own files. It is standard library only, and nothing here needs `pip install`.

## What was built

- `src/genai30/lora/spec.py`: `ModelSpec` counts a transformer's weights from its shape (or a `config.json`) and the weights LoRA adds; `PRESETS` are Llama-style shapes at 1b to 70b
- `src/genai30/lora/memory.py`: GPU memory for LoRA, QLoRA and a full fine-tune, split into weights, adapters, gradients, optimizer state, activations and logits
- `src/genai30/lora/__main__.py`: `python -m genai30.lora`, with an exit code that says whether the job fits a GPU
- `tests/test_day24_lora_calculator.py`: 86 tests

## How to run

```bash
# from the repository root
pytest Day-24             # 86 tests, all offline
python Day-24/demo.py     # parameter counts, a memory table for 16 and 24 GiB GPUs, and what moves the total
```

## What I learned

- LoRA adds `rank x (d_in + d_out)` weights per matrix, a fraction of a percent of the model.
- The frozen base dominates memory, so quantizing it to 4 bits is what makes an 8B model fit on a 16 GiB card.
- A full fine-tune costs about 16 bytes per weight; LoRA keeps gradients and optimizer state for the adapters only.
- Batch and sequence length drive the rest, and these are formula estimates that I did not check on a GPU.

More detail: [days/day24_lora_calculator/README.md](../days/day24_lora_calculator/README.md)
