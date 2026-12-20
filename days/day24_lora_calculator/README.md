# Day 24: LoRA and QLoRA calculator

**Course link:** Week 7, Day 1 (LoRA, QLoRA and the parameter arithmetic behind them).

## What I built

`src/genai30/lora/`, standard library only. It answers two questions before you rent a GPU: how many weights does LoRA train, and how much memory does the job need?

- **`ModelSpec`:** the shape of a decoder-only transformer (hidden size, layers, heads, key-value heads, MLP width, vocabulary). It counts every weight, and `ModelSpec.from_config` reads a Hugging Face `config.json`. `PRESETS` holds Llama-style shapes at 1b, 3b, 7b, 8b, 13b and 70b; their totals equal the published parameter counts, and the tests check that exactly.
- **`lora_params(rank, targets)`:** `rank x (d_in + d_out)` for each target matrix in every layer. `targets` is `attention`, `all-linear`, or names like `q_proj,v_proj`.
- **`weight_bits`:** bits stored per frozen weight. The 4-bit formats also keep a scale per block of 64 weights, which costs 0.5 bit each, or about 0.127 bit with double quantization.
- **`estimate`:** LoRA or QLoRA memory in parts: frozen weights, adapters, gradients, optimizer state, activations, logits. Only the attention and MLP matrices are quantized; embeddings, the output layer and norms stay 16-bit.
- **`full_finetune` and `compare`:** the same breakdown for training every weight, and a four-row table (full, LoRA at 16, 8 and 4 bits).
- **`python -m genai30.lora`:** the command line. With `--gpu` it exits 1 when the estimate does not fit, so a script can check before it launches a job.

## Try it

```bash
pytest tests/test_day24_lora_calculator.py      # 86 tests, all offline
python days/day24_lora_calculator/demo.py       # after pip install -e .
python -m genai30.lora --model 8b --rank 16 --gpu t4 --compare
python -m genai30.lora --model 7b --targets q_proj,v_proj    # 4,194,304 trained weights
python -m genai30.lora --config path/to/config.json --precision bf16 --seq 2048
```

For the 8b shape at rank 16 (batch 1, 1,024 tokens) the estimate is about 121 GiB for a full fine-tune, 16.5 GiB for LoRA on bf16 weights, 10 GiB on int8 weights and 6.8 GiB for QLoRA on 4-bit weights.

## What I learned

- **LoRA's size is `r x (d_in + d_out)`, not `d_in x d_out`.** A 4096 x 4096 matrix has 16.8 million weights; rank 8 adds 65,536 (0.39%). Doubling the rank doubles the adapter, and adding the MLP matrices roughly triples it.
- **After the first step, the frozen weights are most of the memory.** For QLoRA on the 8b shape they are 5.3 of 6.8 GiB. LoRA makes the training state small, because gradients and optimizer state exist only for the adapters. Quantizing the base is what makes it fit on a 16 GiB card.
- **A full fine-tune costs about 16 bytes per weight.** That is 4 for the fp32 weight, 4 for its gradient and 8 for Adam's two states, before any activations. An 8-billion-weight model needs roughly 120 GiB for that alone.
- **Not everything gets quantized.** Embeddings, the output layer and the norms stay 16-bit, and with a 128,000-token vocabulary that is about 2 GiB of the 8b model.
- **Batch and sequence length are what you tune.** Weights are fixed once the model is chosen. Activations grow with batch x sequence, and the logits (batch x sequence x vocabulary) are about 1 GiB per 1,024 tokens with a 128,000-token vocabulary. Gradient checkpointing and flash attention exist to shrink the rest.
- **`lora_alpha` does not appear.** It scales the adapter's output (`alpha / r`) and costs no memory, so it is a quality knob, not a size knob.

## Limits

- **No GPU was used.** Every figure comes from a formula and none was compared with a real training run. Treat the totals as a plan to check, not a promise. I would expect them to be off by tens of percent, mostly in the activations.
- The activation formula (batch x sequence x hidden x (34 + 5 x heads x sequence / hidden) per layer) is a published estimate for GPT-style models with 16-bit activations. The flash-attention and checkpointing variants are simplifications, and so is the 8-bytes-per-logit term.
- Not modelled: the CUDA context and fragmentation (the fit check keeps 1 GiB in reserve), LoRA dropout, training the embeddings or output layer too, DoRA and other variants, several GPUs or sharding, CPU offload, packing, and the temporary buffers used to dequantize weights.
- The adapters are assumed to be fp32, which is what PEFT commonly does when the base is 16-bit; choose `bf16` if yours differ. Optimizer state sizes are the usual ones for the named optimizers.
- Only decoder-only models with the usual attention and MLP layout are counted; mixture-of-experts configs are refused. `from_config` assumes a gated (Llama-style) MLP unless you pass `gated_mlp=False`. The GPU table holds nominal sizes, so real usable memory is a little lower.
- Presets are shapes, not models. Nothing here downloads weights or checks that a config belongs to a real model.
