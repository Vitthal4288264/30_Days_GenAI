# Day 26: TRL SFT training script with a dry run and Weights & Biases hooks

**Course link:** Week 7, Days 3-4 (the SFT trainer, and monitoring a run with Weights & Biases).

## What I built

Three new modules in `src/genai30/lora/`, next to Day 24's calculator and Day 25's config. Day 23's validator reads the data. The heavy libraries (torch, transformers, peft, trl, datasets, wandb) are imported only inside the functions that need them (`run_sft`, `load_model`, `load_tokenizer`, `detect_gpu`, `wandb_run`), so the plan, the data reading and the dry run work without any of them.

- **`sft.py`:** `make_plan` counts the optimizer steps a run will take, the way the Hugging Face Trainer counts them. `read_rows` turns a Day 23 chat JSONL into the rows TRL reads. `preflight` finds what a real run needs and this machine lacks: libraries, `bitsandbytes`, a CUDA GPU for 4-bit loading. `run_sft` builds the real `SFTConfig`, `LoraConfig` and `SFTTrainer` from a Day 25 config, trains, and saves the adapter to `<output_dir>/adapter`.
- **`wandb_hooks.py`:** `wandb_env` makes the environment variables the Trainer's W&B callback reads. `wandb_login_issue` says there is no key before anything is downloaded. `wandb_run` opens the run first, with the whole QLoRA config attached, and closes it afterwards (marked failed if training raised). The Trainer's own callback then joins that run.
- **`train.py`:** `python -m genai30.lora.train`. `--dry-run` checks the config (Day 25), the data (Day 23) and the memory (Day 24), prints the plan and the W&B settings, and loads nothing. Without it, the same checks run first, then the model is loaded and trained. Exit code 1 on any error, one JSON line at the end of a real run.

`pyproject.toml` gains two extras: `train` (the libraries above plus `bitsandbytes` on Linux) and `wandb`.

## Try it

```bash
pytest tests/test_day26_sft_script.py      # 80 tests: 65 offline; the other 15 skip themselves unless torch, transformers, peft, trl and datasets are installed (two also need wandb), and run on the CPU
python days/day26_sft_script/demo.py       # the dry run, and a dry run that stops on bad data
python days/day26_sft_script/demo.py --train   # after pip install -e .[train,wandb]: trains a tiny random model on the CPU, with an offline W&B run
python -m genai30.lora.train --data train.jsonl --model <instruct model id> --dry-run --gpu t4 --shape 8b
```

In a Colab notebook with a T4 runtime (not run there; see Limits). Put `WANDB_API_KEY` (and `HF_TOKEN` for a gated model) in Colab's Secrets, with notebook access on:

```python
!git clone https://github.com/Vitthal4288264/30_Days_GenAI
%cd 30_Days_GenAI
!pip install -q -e ".[train,wandb]"
!python -m genai30.lora.train --data /content/train.jsonl --model <instruct model id> --dry-run
!python -m genai30.lora.train --data /content/train.jsonl --model <instruct model id> --max-steps 5
!python -m genai30.lora.train --data /content/train.jsonl --model <instruct model id> --wandb-project my-sft --wandb-run first-try
```

The data is one `{"messages": [{"role": ..., "content": ...}, ...]}` per line, the format Day 23 validates. `--wandb-mode offline` logs to disk to sync later, and `--wandb-mode disabled` turns it off.

## What I learned

- **The default optimizer needs `bitsandbytes` even without quantization.** `paged_adamw_32bit` is a bitsandbytes optimizer, so an unquantized LoRA run died with an `ImportError` at the first training step, after the model had loaded. That is why `preflight` exists: it says which libraries are missing (and that 4-bit loading needs a GPU) before a model is downloaded. A dry run reports the same things as warnings, because the machine that checks may not be the one that trains.
- **Build the settings before the model.** `SFTConfig` validates what the hardware can do: bf16 on a CPU raises "Your setup doesn't support bf16/gpu" in a few seconds. `run_sft` builds it before loading the model, so a bad setting costs seconds and not a download. The tokenizer is loaded first for the same reason: a model without a chat template cannot take the messages format, and that is also found before the big download.
- **The Trainer's W&B callback joins a run that already exists.** In its source, it calls `wandb.init` only when `wandb.run` is `None`, and then adds its config to the run's. I checked this with real `wandb` in offline mode: after a 3-step run the run held the QLoRA sections (`quant`, `lora`, `train`) and the Trainer's own keys, including `peft_config`, under the run name I gave (a test checks all of this). So opening the run first costs one call and keeps the whole recipe with the curves. `WANDB_WATCH` is off in the environment I build, because watching gradients slows training.
- **The plan matches the Trainer.** Per epoch the Trainer takes `ceil(ceil(examples / batch) / grad_accum)` steps and `ceil(epochs x that)` in total, with `max_steps` winning when it is positive. Four real runs (10, 7, 5 and 4 examples with different batch, accumulation and epoch settings) took exactly the steps `make_plan` said. Packing and several GPUs change the count; the plan does not model either, and the script warns when packing is on.
- **The loss covers every token by default.** In TRL 1.20 `assistant_only_loss` is `False`: the loss is computed over the whole sequence, system and user turns included. So the `weight: 0` that Day 23's format allows does nothing here, and Day 23's "tokens trained on" line would be wrong for this trainer. The script drops that line, says what the loss covers, and warns when it sees a weight of 0. `assistant_only_loss` needs a chat template with generation markers, which most models do not have, so it is not in the config.
- **TRL no longer prepares a quantized model for you.** In TRL 1.20.0's `SFTTrainer` source there is no call to peft's `prepare_model_for_kbit_training` (only its experimental trainers have one). It casts the adapter weights to bf16 itself when the model is quantized and bf16 is on. This script does not call the peft function either. What older TRL versions did, I did not check.
- **A T4 has to be told.** `detect_gpu` returns `"t4"` for a CUDA device whose name contains T4 (tested with a stand-in torch, not a real T4), so Day 25's `recommend` picks fp16 on it, and the memory check uses the 16 GiB row. Any other GPU is passed as its measured GiB, with the default bf16. In transformers' source, bf16 on a GPU that lacks it raises when the settings are built, so that case fails early with the library's message; I ran this only on a CPU.
- **A run leaves two copies of the result.** On transformers 5.27.1 the final step also wrote a `checkpoint-<steps>` folder (adapter, optimizer state, scheduler, RNG state) next to `adapter/`, even with `save_steps` far above the step count. `adapter/` is the folder to keep.

## Limits

- **Never run on a GPU, on Colab, or with a real model.** What ran: the real libraries (torch 2.16.0, transformers 5.27.1, peft 0.22.0, trl 1.20.0, datasets 5.2.0, wandb 0.32.0) on a CPU, training a random 2-layer Llama of 37,000 weights, unquantized, with `adamw_torch`, plus W&B in offline and disabled modes. The model, a tokenizer trained on one sentence and the data were all made in the test, because `huggingface.co` is not reachable from where this ran. The loss of that model barely moves (about 5.69, which is ln of its 295-token vocabulary): the runs prove the plumbing, not that fine-tuning works.
- **The quantized path is only checked for wiring.** `load_model` is tested against a stand-in for transformers: it passes the 4-bit arguments, `dtype` and `device_map` as expected. 4-bit loading, `bitsandbytes`, the paged optimizers, `peak_gib` (it reads `torch.cuda.max_memory_allocated`, so it is `null` on a CPU) and online W&B have not run. The idea is to compare `peak_gib` with the dry run's "memory: about N GiB" line on the first real run; that is Day 24's formula, and I have no measurement of it.
- **Version floors.** `torch`, `transformers`, `peft` and `trl` keep Day 25's floors, which come from the argument names. `datasets`, `wandb` and `bitsandbytes` have no floor, because I only ran the newest of each. `load_model` passes `dtype=`, which I ran only on transformers 5.27.1; I believe 4.56 introduced it, and the `train` extra asks for 4.57 or newer.
- **The script keeps errors short.** A failure during training prints `failed: <ErrorType>: <message>` and exits 1, with no traceback. To see one, call `run_sft` from Python.
- **Not covered:** an evaluation set (Day 27 does the perplexity side), resuming from a checkpoint, merging the adapter or pushing it to the Hub, several GPUs, `assistant_only_loss`, prompt-completion data, and chat templates for models that have none.
