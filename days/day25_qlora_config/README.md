# Day 25: QLoRA config builder with validation

**Course link:** Week 7, Days 2-3 (hyperparameters and the training config).

## What I built

Three new modules in `src/genai30/lora/`, next to Day 24's calculator. Standard library only; the real libraries (`transformers`, `peft`, `trl`) are imported lazily and only by `build_objects`.

- **`config.py`:** a QLoRA run as plain data. `Quantization` (bits, NF4 or FP4, double quantization, compute dtype), `Lora` (rank, alpha, dropout, target modules, bias) and `Training` (batch, learning rate, schedule, optimizer, sequence length, precision, W&B switch and the rest) sit inside one `QLoRAConfig`. It saves to JSON, loads strictly (a mistyped key is an error, not a silent default), and `updated({"lora": {"rank": 32}})` returns a changed copy. `bnb_kwargs()`, `peft_kwargs()` and `sft_kwargs()` give the keyword arguments for `BitsAndBytesConfig`, `LoraConfig` and `SFTConfig`. `recommend(gpu, spec)` returns starting settings: float16 on a T4, and the paper's lower learning rate and dropout for a model of 30B weights or more.
- **`check.py`:** `check(config, spec, gpu)` returns every problem at once, as errors and warnings. Errors: a wrong type, a value out of range, an unknown name, a target module the model does not have, and a job that Day 24's formula says does not fit the GPU. Warnings: bf16 on a T4, training precision that does not match the compute dtype, a `constant` schedule with warmup, `epochs` that `max_steps` overrides, float32 compute, an unusual learning rate. `summarize` prints the plan in a few lines.
- **`config_cli.py`:** `python -m genai30.lora.config_cli new | check`. It exits 1 on an error, so a script can stop before it launches a job. `new` will not write a config that has errors.

## Try it

```bash
pytest tests/test_day25_qlora_config.py      # 153 tests, all offline (3 more run only if torch, transformers, peft and trl are installed, and 1 needs a GPU)
python days/day25_qlora_config/demo.py       # after pip install -e .
python -m genai30.lora.config_cli new --gpu t4 --shape 8b --set lora.rank=16 --out qlora.json
python -m genai30.lora.config_cli check qlora.json --gpu a100-40 --shape 8b
pip install -e .[qlora]                      # then QLoRAConfig.load("qlora.json").build_objects() makes the real objects
```

## What I learned

- **The paper gives most of a recipe.** NF4 with double quantization and bf16 compute, `r=64`, `alpha=16` on all linear layers, learning rate 2e-4 (1e-4 for 33B and 65B), batch 16 (7B and 13B; 32 and 64 for the larger two), max grad norm 0.3, dropout 0.1 up to 13B and 0.05 above that, a constant schedule, and paged optimizers. These are the defaults here. I checked each against the paper's text and its hyperparameter table. The paper does not name AdamW, so `paged_adamw_32bit` is my reading of "paged optimizer".
- **`alpha` is not tuned on its own.** The paper kept it at 16 and searched the learning rate, because the two are proportional. It also found that rank barely matters once every linear layer has an adapter, so *where* the adapters go matters more than how big they are. That is why the default targets are all seven matrices.
- **Config bugs come from version drift.** `warmup_ratio` was deprecated in transformers 5.0 and is gone by 5.27, where `warmup_steps` takes a float. TRL's `max_seq_length` became `max_length` in 0.19 (the old name was removed in 0.20). So the config stores `warmup_steps` as a plain count, which every version accepts, and emits `max_length`. `SFTConfig` also switches `bf16` on by itself unless `fp16` is set, so the config always passes both flags.
- **`constant` ignores warmup.** In transformers' scheduler code the `constant` schedule is built without the warmup argument, so `warmup_steps` is silently dropped. `constant_with_warmup` is the one that uses it, and that is the default here.
- **A T4 is Turing, so it has no native bf16.** The same config that runs on an A100 needs fp16 compute and fp16 training there. The checker says so, and `recommend` picks fp16 for a T4.
- **Validation is cheap, and mistakes are not.** Reporting every problem in one pass, with the field name (`lora.rank`), means one edit instead of one failed run per typo. Wrong JSON types and `NaN` are caught too, because `json.loads` accepts both.
- **The all-linear rank-64 default is about 168M trained weights on the 8b shape, 2.09% of the model.** By Day 24's formula that is about 9.2 GiB at batch 1 and 1,024 tokens, so it fits a 16 GiB T4. The 70b shape needs about 51.6 GiB and fails the check on anything under 80 GiB.

## Limits

- **Nothing was trained, and no model was loaded.** The config's arguments were passed to the real classes on a CPU machine with torch 2.16, transformers 5.27.1, peft 0.22.0 and trl 1.20.0, and the 3 tests that do that pass. The `SFTConfig` one switches both mixed-precision flags off, because `SFTConfig` refuses bf16 and fp16 without a GPU. For the same reason `QLoRAConfig.build_objects` was only run against stand-in classes; its real test needs a GPU and was skipped. The 3 real-library tests skip by themselves when the libraries are missing (`pip install -e .[qlora,dev]` installs them).
- **Names were also read across versions** (without importing the code): transformers 4.57.0, 5.0.0 and 5.27.1, TRL 0.19.1, 0.20.0 and 1.20.0, and peft 0.22.0. Every argument the config emits exists in each. That checks names, not behaviour, and only the newest release of each was built for real. Older peft releases were not read; the names it uses are long-standing.
- **`gradient_checkpointing` is on its way out.** Running the real class showed what the source reading did not: transformers 5.27 warns that `gradient_checkpointing` and `gradient_checkpointing_kwargs` are deprecated and will be removed in v6, in favour of `activation_checkpointing` and `activation_checkpointing_kwargs`. The config still emits the old names, which all three versions above accept. Expect to change them when you move to v6.
- **The paper's values are for the paper's setup:** LLaMA models from 7B to 65B on instruction data, with its own training code. They are starting points, not tuned for your model or data. The warmup (10 steps), `max_length` (1,024), `save_steps` (200), `logging_steps` (10) and optimizer defaults are my choices.
- **The thresholds behind the warnings are rules of thumb of mine** (a learning rate outside 1e-5 to 1e-3, for example). The bf16-on-T4 check is a warning, not an error, because depending on the PyTorch version bf16 is refused or emulated slowly there. I could not test it on a T4.
- **The memory check is Day 24's formula, not a measurement.** It is only as good as that estimate, and it assumes `max_length` tokens in every sequence.
- Not covered: DoRA, rsLoRA and the other peft options, dataset and chat-template settings, `assistant_only_loss`, evaluation settings, multi-GPU, how the model is loaded (`device_map`, dtype), and optimizers outside Day 24's table of four.
