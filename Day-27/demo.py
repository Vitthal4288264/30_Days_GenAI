"""Demo: what loss and perplexity mean, a base-versus-tuned report, and with --train a real one on a tiny model.

The first half needs only the standard library. --train needs `pip install -e .[train]` (torch, transformers, peft, trl,
datasets): it trains a LoRA adapter on a random Llama of 37,000 weights for a few seconds on the CPU, then scores the base
model and the tuned one on rows held out from training. Nothing is downloaded and no GPU or key is used.
Run: python Day-27/demo.py [--train]
"""

import math
import os
import random
import sys
import tempfile
from pathlib import Path

for _name in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ.setdefault(_name, "1")  # the model and tokenizer are built here: keep the libraries from looking anything up
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.lora import (QLoRAConfig, bits_per_token, compare_logprobs, cross_entropy, log_softmax, make_plan,  # noqa: E402
                          perplexity, run_sft, score)
from genai30.lora.evaluate import compare_models, hf_scorers, leaked, reply_logprobs  # noqa: E402


def conversation(i: int) -> list:
    return [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": f"What is {i}+{i}?"},
            {"role": "assistant", "content": str(i + i)}]


def tiny_model_and_tokenizer():
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    core = Tokenizer(models.BPE(unk_token="<unk>"))
    core.pre_tokenizer, core.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    core.train_from_iterator(["what is the sum of two numbers answer briefly"] * 5, trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<unk>", "<pad>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="<unk>", pad_token="<pad>", eos_token="<|end|>")
    tokenizer.chat_template = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
                               "{% if add_generation_prompt %}<|assistant|>{% endif %}")
    torch.manual_seed(0)  # the same seed gives the same weights, so calling this twice gives two identical base models
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                         pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id))
    return model.eval(), tokenizer


def what_the_numbers_mean() -> None:
    print("== what the numbers mean ==")
    vocab = 295
    chance = cross_entropy([log_softmax([0.0] * vocab)[0]] * 5)
    print(f"knows nothing about {vocab} tokens:  loss {chance:.3f} nats, perplexity {perplexity(chance):.1f}   (the vocabulary size)")
    half = cross_entropy([math.log(0.5)] * 5)
    print(f"gives every right token 0.5:     loss {half:.3f} nats, perplexity {perplexity(half):.1f}, {bits_per_token(half):.0f} bit per token")
    pooled = score([[math.log(0.5)], [math.log(0.125)] * 3])
    print(f"a 1-token reply at perplexity 2 and a 3-token reply at perplexity 8: the mean of the two is 5.0, "
          f"the pooled perplexity is {pooled.perplexity:.3f} (a long reply weighs more)")


def a_report_from_made_up_scores() -> None:
    print("\n== a report from made-up log-probabilities: 12 examples, the tuned model about 0.6 nats better per token ==")
    rng = random.Random(0)
    base = [[-rng.uniform(2.0, 4.0) for _ in range(rng.randint(2, 4))] for _ in range(12)]
    tuned = [[-max(0.05, -x - rng.uniform(0.3, 0.9)) for x in example] for example in base]
    print(compare_logprobs(base, tuned).format())


def rows_that_leak() -> None:
    print("\n== held-out rows that were also trained on ==")
    train = [{"messages": conversation(i)} for i in range(10)]
    held = [{"messages": conversation(i)} for i in (4, 10, 11)]
    print(f"{leaked(held, train)} of {len(held)} held-out rows are word for word in the training data: "
          "a model scores well on text it has seen, so drop them before trusting the numbers")


def a_real_run() -> None:
    print("\n== a real run: LoRA on a tiny random model for a few seconds, then base versus tuned on held-out rows ==")
    work = Path(tempfile.mkdtemp(prefix="eval-demo-"))
    train = [{"messages": conversation(i)} for i in range(60) if i % 4 != 3]
    held = [conversation(i) for i in range(60) if i % 4 == 3]
    config = QLoRAConfig().updated({
        "quant": {"bits": 16, "compute_dtype": "float32"}, "lora": {"rank": 8, "alpha": 64, "dropout": 0.0},
        "train": {"output_dir": str(work / "out"), "batch_size": 4, "grad_accum": 1, "max_length": 64, "logging_steps": 1000,
                  "save_steps": 1000, "gradient_checkpointing": False, "optimizer": "adamw_torch", "learning_rate": 3e-3,
                  "epochs": 6, "warmup_steps": 0, "lr_scheduler": "constant", "max_grad_norm": 1.0}})
    model, tokenizer = tiny_model_and_tokenizer()
    print(make_plan(config, len(train)).format())
    result = run_sft(config, train, model=model, tokenizer=tokenizer, overrides={"bf16": False, "fp16": False, "use_cpu": True})
    print(f"trained {result['steps']} steps; the loss it logged covers every token, prompts too: {result['loss']:.3f}")
    print(f"\n{len(train)} rows trained on, {len(held)} held out ({leaked([{'messages': c} for c in held], train)} of them also in the training data)")
    base, tuned = hf_scorers(config, result["adapter"], model=tiny_model_and_tokenizer()[0], tokenizer=tokenizer)
    print(f"a model that knows nothing would have loss {math.log(len(tokenizer)):.3f} (ln of {len(tokenizer)} tokens)\n")
    print(compare_models(held, base, tuned).format())
    chat = held[-1]
    names = tokenizer.convert_ids_to_tokens(tokenizer(chat[-1]["content"] + "<|end|>", add_special_tokens=False)["input_ids"])
    print(f"\ntoken by token, the reply to {chat[1]['content']!r}:   ln p under base, tuned")
    for name, a, b in zip(names, base(chat), tuned(chat)):
        print(f"  {name:8} {a:8.3f} {b:8.3f}")
    fresh = tiny_model_and_tokenizer()[0]
    gap = max(abs(a - b) for c in held for a, b in zip(base(c), reply_logprobs(fresh, tokenizer, c)))
    print(f"\nwith the adapter switched off the model is the base model again: the largest difference from a fresh copy is {gap:.1e}")


def main() -> None:
    what_the_numbers_mean()
    a_report_from_made_up_scores()
    rows_that_leak()
    if "--train" in sys.argv:
        a_real_run()
    else:
        print("\n(add --train to train a tiny model for real on the CPU and score it)")


if __name__ == "__main__":
    main()
