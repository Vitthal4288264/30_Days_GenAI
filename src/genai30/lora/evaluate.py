"""Day 27: score a base model and its fine-tuned LoRA adapter on held-out chat rows, and report the difference.

    python -m genai30.lora.evaluate --data heldout.jsonl --adapter outputs/qlora/adapter
    python -m genai30.lora.evaluate --data heldout.jsonl --adapter outputs/qlora/adapter --config qlora.json --train-data train.jsonl

What is scored is the last (assistant) message of each row, token by token, given everything before it as the prompt,
rendered with the chat template the way the model is asked at inference. The prompt itself is not scored. The base model
is the same loaded model with the adapter switched off, so both sides run on one copy of the weights. Exit code 0 on
success, 1 on any error; the report goes to stdout, problems to stderr.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from .check import Issue, errors
from .config import QLoRAConfig, recommend
from .config_cli import parse_changes
from .loss import Comparison, compare_logprobs
from .sft import detect_gpu, load_model, load_tokenizer, read_rows
from .train import data_issues

Scorer = Callable[[list[dict]], list[float]]  # a conversation ending in the reply to score -> that reply's token log-probabilities


def reply_rows(rows: list[dict]) -> list[list[dict]]:
    """The conversations of Day 26's rows, each checked to end with the assistant reply that gets scored."""
    for number, row in enumerate(rows, 1):
        if row["messages"][-1]["role"] != "assistant" or len(row["messages"]) < 2:
            raise ValueError(f"example {number} must end with an assistant reply that follows at least one other message")
    return [row["messages"] for row in rows]


def leaked(heldout: list[dict], train: list[dict]) -> int:
    """How many held-out conversations also appear, word for word, in the training data: a model scores well on text it has seen."""
    seen = {json.dumps(row["messages"]) for row in train}
    return sum(json.dumps(row["messages"]) in seen for row in heldout)


def reply_logprobs(model: Any, tokenizer: Any, messages: list[dict]) -> list[float]:
    """ln p of each token of the last message under ``model``, given everything before it. Needs torch."""
    import torch

    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    whole = tokenizer.apply_chat_template(messages, tokenize=False)
    if not whole.startswith(prompt):
        raise ValueError("this chat template does not render the prompt as the start of the finished chat, so the reply cannot be found")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(whole, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    if not prompt_ids or ids[0, :len(prompt_ids)].tolist() != prompt_ids:
        raise ValueError("the prompt and the finished chat do not tokenize alike where the reply starts, so its tokens cannot be told apart")
    if ids.shape[1] == len(prompt_ids):
        raise ValueError("the reply has no tokens")
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, len(prompt_ids) - 1:-1].float()  # position i predicts token i + 1
    return torch.log_softmax(logits, dim=-1).gather(1, ids[0, len(prompt_ids):, None])[:, 0].tolist()


def hf_scorers(config: QLoRAConfig, adapter: str, *, model: Any = None, tokenizer: Any = None) -> tuple[Scorer, Scorer]:
    """``(base, tuned)``, two scorers over one loaded model. Pass ``model`` and ``tokenizer`` to skip the load."""
    from peft import PeftModel

    tokenizer = load_tokenizer(config) if tokenizer is None else tokenizer
    tuned_model = PeftModel.from_pretrained(load_model(config) if model is None else model, adapter).eval()  # eval: no LoRA dropout

    def base(messages: list[dict]) -> list[float]:
        with tuned_model.disable_adapter():
            return reply_logprobs(tuned_model, tokenizer, messages)

    return base, lambda messages: reply_logprobs(tuned_model, tokenizer, messages)


def compare_models(conversations: list[list[dict]], base: Scorer, tuned: Scorer, *, limit: int | None = None) -> Comparison:
    """Score the first ``limit`` conversations (all of them by default) with both scorers and compare."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    chosen = conversations[:limit]
    return compare_logprobs([base(c) for c in chosen], [tuned(c) for c in chosen])


def needs(config: QLoRAConfig) -> list[Issue]:
    """What scoring needs here and does not find. 4-bit and 8-bit loading need a CUDA GPU, as in training."""
    wanted = ["torch", "transformers", "peft"] + (["bitsandbytes"] if config.quant.bits != 16 else [])
    missing = [name for name in wanted if importlib.util.find_spec(name) is None]
    issues = [Issue("error", "libraries", f"not installed: {', '.join(missing)}; pip install {' '.join(missing)}")] if missing else []
    if config.quant.bits != 16 and detect_gpu() is None:
        issues.append(Issue("error", "gpu", "4-bit and 8-bit loading need a CUDA GPU; on a CPU pass --set quant.bits=16 --set quant.compute_dtype=float32"))
    return issues


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m genai30.lora.evaluate", description="Perplexity of a base model and its LoRA adapter.")
    parser.add_argument("--data", required=True, help="held-out chat JSONL (Day 23's format); each row ends with the reply to score")
    parser.add_argument("--adapter", required=True, help="the adapter folder Day 26 saved, <output_dir>/adapter")
    parser.add_argument("--model", help="the base model; default: the one the adapter was trained on")
    parser.add_argument("--config", help="the Day 25 config used for training, so the base loads quantized the same way")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="for example quant.bits=16")
    parser.add_argument("--train-data", help="the training JSONL, to warn about held-out rows that appear in it")
    parser.add_argument("--limit", type=int, help="score only the first N rows")
    parser.add_argument("--json", action="store_true", help="print the numbers as one JSON object")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be at least 1")
        saved = json.loads(Path(args.adapter, "adapter_config.json").read_text(encoding="utf-8"))
        changes = parse_changes(args.set)
        config = (QLoRAConfig.load(args.config) if args.config else recommend(detect_gpu())).updated(changes)
        config = config.updated({"model": args.model or config.model or saved.get("base_model_name_or_path", "")})
        rows, report, _ = read_rows(args.data)
        issues = data_issues(report) + needs(config)
        if not config.model:
            issues.append(Issue("error", "model", "needs a base model: pass --model or set it in the config"))
        if report.ok:
            conversations = reply_rows(rows)
            if args.train_data and (count := leaked(rows, read_rows(args.train_data)[0])):
                issues.append(Issue("warning", "data", f"{count} held-out row(s) also appear in the training data; the scores will look better than they are"))
    except (OSError, ValueError, TypeError) as err:  # json.JSONDecodeError is a ValueError
        print(f"failed: {err}", file=sys.stderr)
        return 1
    for issue in issues:
        print(issue, file=sys.stderr)
    if errors(issues) or not report.ok:
        return 1
    try:
        base, tuned = hf_scorers(config, args.adapter)
        result = compare_models(conversations, base, tuned, limit=args.limit)
    except Exception as err:  # a missing library or model, a CUDA error, a template that cannot be scored: say it plainly
        print(f"failed: {type(err).__name__}: {err}", file=sys.stderr)
        return 1
    print(json.dumps(result.to_dict()) if args.json else result.format())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
