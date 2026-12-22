"""Offline demo: the training script's dry run, and with --train a real 3-step training run of a tiny model on the CPU.

The dry run needs only the standard library. --train needs `pip install -e .[train,wandb]`. The model is a random Llama
of 37,000 weights with a tokenizer trained on one sentence, so nothing is downloaded and no GPU or key is used; the
Weights & Biases run is offline and is written to a temporary folder.
Run: python Day-26/demo.py [--train]
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.lora import QLoRAConfig, make_plan, read_rows, run_sft, wandb_env, wandb_run  # noqa: E402
from genai30.lora.train import main as train_script  # noqa: E402


def chat(i: int, **reply_extra) -> dict:
    return {"messages": [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": f"What is {i}+{i}?"},
                         {"role": "assistant", "content": str(i + i), **reply_extra}]}


def write(path: Path, rows: list, extra_lines: tuple = ()) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + "".join(line + "\n" for line in extra_lines), encoding="utf-8")
    return str(path)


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
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                         pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id))
    return model, tokenizer


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="sft-demo-"))
    good = write(work / "train.jsonl", [chat(i) for i in range(24)])

    print("== dry run: 8B model on a free Colab T4, Weights & Biases offline ==")
    train_script(["--data", good, "--model", "org/your-instruct-model", "--dry-run", "--gpu", "t4", "--shape", "8b",
                  "--wandb-project", "sft-demo", "--wandb-mode", "offline"])

    print("\n== the same run on a data file with problems: it stops before any model is touched ==")
    broken = write(work / "broken.jsonl", [chat(i, weight=0) for i in range(3)], extra_lines=("not json", '{"messages": []}'))
    print("exit code", train_script(["--data", broken, "--model", "org/your-instruct-model", "--dry-run", "--gpu", "t4"]))

    if "--train" not in sys.argv:
        print("\n(add --train to train a tiny model for real on the CPU)")
        return
    print("\n== a real run: 3 optimizer steps of LoRA on a tiny random model, logged to an offline W&B run ==")
    os.environ["WANDB_DIR"] = str(work)
    model, tokenizer = tiny_model_and_tokenizer()
    rows = read_rows(good)[0][:10]
    config = QLoRAConfig().updated({"quant": {"bits": 16, "compute_dtype": "float32"}, "lora": {"rank": 4, "alpha": 8},
                                    "train": {"output_dir": str(work / "out"), "batch_size": 2, "grad_accum": 2, "max_length": 64,
                                              "logging_steps": 1, "optimizer": "adamw_torch", "report_to": "wandb"}})
    print(make_plan(config, len(rows)).format())
    with wandb_run(config, wandb_env("sft-demo", mode="offline"), "tiny-cpu") as run:
        result = run_sft(config, rows, run_name="tiny-cpu", model=model, tokenizer=tokenizer,
                         overrides={"bf16": False, "fp16": False, "use_cpu": True})
        run.summary.update({"loss": result["loss"]})
    print(json.dumps(result))
    print("adapter files:", ", ".join(sorted(p.name for p in Path(result["adapter"]).iterdir())))


if __name__ == "__main__":
    main()
