# Day 27: Fine-tune evaluation: cross-entropy, perplexity and a base-versus-tuned report

**Course link:** Week 7, Day 5 (the loss, and running inference on the fine-tuned model).

## What I built

Two new modules in `src/genai30/lora/`, next to Day 26's training script. Day 26's `read_rows` reads the held-out data and its `load_model` and `load_tokenizer` load the model, so the base is loaded the way it was trained. torch, transformers and peft are imported only inside the functions that need them.

- **`loss.py` (standard library only):** `log_softmax`, `cross_entropy` (the mean of -ln p over the tokens scored, in nats), `perplexity` (exp of that, infinity instead of an `OverflowError`), `bits_per_token`, and `score`, which pools many examples. `compare_logprobs(base, tuned)` takes the log-probabilities each model gave the same tokens and returns a `Comparison`: the two pooled scores, the per-example differences, wins, losses and ties, a standard error on the mean difference, a verdict, and `.format()` / `.to_dict()` for the report and for strict JSON.
- **`evaluate.py`:** `reply_logprobs(model, tokenizer, messages)` renders the conversation with the chat template, finds where the last (assistant) message starts and returns the log-probability of each of its tokens, given everything before it. `hf_scorers(config, adapter)` loads the base model once, puts the adapter on it, and returns two scorers: the tuned one, and the base one, which runs the same model inside `disable_adapter()`. `compare_models` runs both over the held-out conversations. `leaked` counts held-out rows that also appear word for word in the training data. `python -m genai30.lora.evaluate` is the command line.
- `pyproject.toml` gains an `eval` extra (torch, transformers, peft, and bitsandbytes on Linux): everything `train` has, without trl and datasets.

## Try it

```bash
pytest tests/test_day27_finetune_eval.py   # 64 tests: 52 offline; the other 12 skip themselves unless torch, transformers, peft and tokenizers are installed (4 also need trl and datasets), and run on the CPU
python days/day27_finetune_eval/demo.py            # what the numbers mean, a report from made-up scores, a leak check
python days/day27_finetune_eval/demo.py --train    # after pip install -e .[train]: trains a tiny random model for a few seconds, then base versus tuned
python -m genai30.lora.evaluate --data heldout.jsonl --adapter outputs/qlora/adapter --config qlora.json --train-data train.jsonl
```

On a CPU, add `--set quant.bits=16 --set quant.compute_dtype=float32`: 4-bit loading needs a GPU and the command says so before loading anything. Without `--model` the base model is the one named in the adapter's own `adapter_config.json`. In a Colab notebook after Day 26's training run (not run there; see Limits):

```python
!pip install -q -e ".[eval]"
!python -m genai30.lora.evaluate --data /content/heldout.jsonl --adapter outputs/qlora/adapter --config qlora.json --train-data /content/train.jsonl
```

The held-out file is Day 23's chat JSONL, and each row must end with the assistant reply to score. A sample of what the report looks like (the `--train` demo: a random 2-layer Llama of 37,000 weights, a LoRA adapter trained for 72 steps on 45 rows, 15 rows held out):

```
scored 47 tokens in 15 examples
                      base      tuned     change
loss (nats)         5.6398     5.2940    -0.3458
perplexity          281.41     199.13     0.708x
bits per token       8.137      7.638     -0.499
tuned is better on 15 of 15 examples, worse on 0, level on 0
mean change per example -0.3481 +/- 0.0220 nats: tuned is better
```

## What I learned

- **A model that knows nothing has perplexity equal to its vocabulary.** For the 295-token tokenizer that is ln 295 = 5.687 nats. The random base scored 5.640, a perplexity of 281, so that is the number any tuned model has to beat, and a result near it means nothing was learned. The test checks that a random model lands within 0.15 nats of ln V.
- **Pooled and averaged perplexity differ, and the Trainer's `eval_loss` is both.** Pooling weighs every token equally, so a long reply counts more than a short one. I cross-checked against TRL's own `eval_loss` on prompt-completion rows (loss on the completion only): with an evaluation batch size of 1 it equalled the mean of the examples' losses (5.64200 against my 5.64199), and with the whole set in one batch it equalled the token-pooled loss (5.63983 against my 5.63983). It averages per batch, so it changes with the batch size. A test pins both. This was on TRL 1.20.0 and transformers 5.27.1.
- **The loss in the training log is not this number.** Day 26's loss covers every token, system and user turns included. Here the trainer logged 5.23 over the run while the base scored 5.64 on held-out replies. The prompts repeat, so they are cheap; the replies are what is left to learn. This script scores the reply only, which is what a person asking the model a question will see.
- **Switching the adapter off gives the base model back exactly.** `disable_adapter()` scored the held-out rows with a largest difference of 0.0 from a fresh copy of the base model, so both sides run on one copy of the weights: half the memory of loading two, and no chance of the two differing in how they were loaded. An adapter that was never trained ties on every example, because LoRA's B matrix starts at zero.
- **Look at the examples, not only the average.** The differences are per example and paired, so how hard each example is cancels out; the standard error then says whether "tuned is better" is more than noise. It is a rough 95% interval from a normal approximation, which I would trust from about 30 examples, and with one example the verdict says one is not enough.
- **Score the prompt the way the model is asked.** The prompt is rendered with `add_generation_prompt=True`, so the reply is scored as it would be generated. The code refuses a chat template that does not render that prompt as the start of the finished chat, and a tokenizer that splits the prompt and the whole chat differently where the reply starts, because it could not tell the reply's tokens apart.
- **Held-out rows must not be training rows.** A model scores well on text it has seen. `leaked` catches word-for-word repeats (the demo finds 1 of 3) and the command warns when `--train-data` is given.
- **Python gotchas I hit.** Exporting a function named `perplexity` from the package hid a module of that name, so the module is `loss.py`. And importing `evaluate` from the package's `__init__` makes `python -m genai30.lora.evaluate` run the file twice and print a `RuntimeWarning` before its own output (it broke a test of the error message), so `evaluate` stays out of `__init__`, as `train` does.

## Limits

- **Never run on a GPU, on Colab, with a real model, or with 4-bit loading.** What ran: the real libraries (torch 2.16.0, transformers 5.27.1, peft 0.22.0, trl 1.20.0, datasets 5.2.0) on a CPU, scoring a random 2-layer Llama with a tokenizer trained on one sentence, built in the test because `huggingface.co` is not reachable from where this ran. The improvement in the demo (perplexity 281 to 199) shows the plumbing works, not that fine-tuning does: the model is random and cannot do arithmetic, and in the one reply printed the biggest gain was on the end-of-turn token.
- **Only the tiny chat template was tried.** A real template (Llama, Qwen, Mistral) may add text to a finished assistant turn that the generation prompt lacks, such as thinking tags; the code then stops with an error and does not guess. I have not run one.
- **Perplexity is not quality.** It says how well the model predicts the reference replies, not whether what it generates is right or good. No generation and no LLM judge here.
- **One tokenizer.** Both sides must score the same tokens; models with different tokenizers need a per-character measure, which is not built. Rows are scored one at a time with no truncation, so a long set is slow, and a sequence longer than the model's context fails with the library's own error.
- **Adapter only.** The base is the same model with the adapter off; a merged model has nothing to switch off, so it is not supported. With a quantized base both numbers are for the quantized base.
- **`leaked` is exact.** It does not find near-duplicates.
- **Tests checked by breaking the code.** I changed the code in 12 ways (an off-by-one in the logits slice, the adapter not switched off for the base side, a flipped sign, a population variance, a verdict that ignores the interval, and so on) and ran the tests after each: 11 were caught, after I added two tests for a gain that sits inside the noise. The one that survives is the `.eval()` call on the tuned model: PEFT's `from_pretrained` already puts the model in eval mode, so it is a guard against a PEFT change that no test can see. A test does pin that scores repeat exactly with a dropout adapter on a base left in train mode.
