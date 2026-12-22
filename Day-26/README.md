# Day 26: TRL SFT training script with a dry run and Weights & Biases hooks

A self-contained snapshot. The script extends Day 25's `lora` package, so that package is carried forward with the new modules applied on top, together with the two pieces it reads data with: Day 23's chat-JSONL validator (`finetune`) and Day 3's token counter (`llm`). Nothing needs `pip install` to run the dry run. The heavy libraries (torch, transformers, peft, trl, datasets, wandb) are imported only when a real run, `--train` in the demo, or a W&B run needs them.

## What was built

- `src/genai30/lora/sft.py`: `make_plan` (optimizer steps, counted the way the Hugging Face Trainer counts them), `read_rows` (Day 23 chat JSONL to the rows TRL reads), `preflight` (missing libraries, `bitsandbytes`, no GPU for 4-bit loading), `detect_gpu`, `load_tokenizer`, `load_model` and `run_sft`, which builds the real `SFTConfig`, `LoraConfig` and `SFTTrainer`, trains, and saves the adapter
- `src/genai30/lora/wandb_hooks.py`: the W&B environment variables, a missing-key check that runs before any download, and `wandb_run`, which opens the run with the whole QLoRA config attached so the Trainer's callback joins it
- `src/genai30/lora/train.py`: `python -m genai30.lora.train --data train.jsonl --model <id> [--dry-run]`; exits 1 on any error and prints one JSON line when a real run ends
- `src/genai30/lora/*` (the rest), `finetune/`, `llm/`: Day 25's config builder and checker, Day 24's calculator, Day 23's validator and Day 3's token counter, carried forward unchanged
- `tests/test_day25_qlora_config.py` and `tests/test_day26_sft_script.py`: Day 26's has 80 tests, 65 of them offline; the other 15 skip themselves unless torch, transformers, peft, trl and datasets are installed (two also need wandb), and run on the CPU

## How to run

```bash
# from the repository root
pytest Day-26               # 218 passed, 19 skipped with only pytest installed
python Day-26/demo.py       # the dry run, and a dry run that stops on bad data
python Day-26/demo.py --train    # after pip install torch transformers peft trl datasets wandb: trains a tiny random model on the CPU
PYTHONPATH=Day-26/src python -m genai30.lora.train --data train.jsonl --model <instruct model id> --dry-run --gpu t4 --shape 8b
```

## What I learned

- The default optimizer `paged_adamw_32bit` needs `bitsandbytes` even without quantization, and the Trainer only says so at the first step, after the model has loaded. `preflight` reports it before.
- `SFTConfig` rejects settings the hardware cannot run (bf16 on a CPU, for one), so `run_sft` builds it before loading the model: a mistake costs seconds, not a download.
- The Trainer's W&B callback joins a run that already exists, so opening it first stores the whole QLoRA config with the curves. Checked with real `wandb` in offline mode.
- `make_plan` matched the steps the Trainer took in four real runs. The loss covers every token by default in TRL 1.20 (`assistant_only_loss` is off), so Day 23's `weight: 0` does nothing here and the script says so.
- Not run on a GPU, on Colab, with `bitsandbytes`, or with a real model; the real libraries trained a random 37,000-weight Llama on a CPU.

More detail, the Colab cells and the limits: [days/day26_sft_script/README.md](../days/day26_sft_script/README.md)
