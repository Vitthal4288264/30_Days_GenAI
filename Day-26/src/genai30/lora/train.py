"""Day 26: the training script. ``python -m genai30.lora.train --data train.jsonl --model <id> [--dry-run]``.

    python -m genai30.lora.train --data train.jsonl --model <id> --dry-run         # check everything, load nothing
    python -m genai30.lora.train --data train.jsonl --model <id> --max-steps 5     # a short test on the GPU first
    python -m genai30.lora.train --data train.jsonl --config qlora.json --wandb-project my-sft

A dry run checks the config (Day 25), the data (Day 23) and the memory (Day 24), then prints the plan, and a real run
would stop on the same errors. Exit code 0 on success, 1 on any error. Problems go to stderr, the plan to stdout, and a
real run ends with one JSON line: steps, loss, adapter path and peak GPU memory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from ..finetune.validate import Report
from .check import Issue, check, errors, summarize
from .config import QLoRAConfig, recommend
from .config_cli import parse_changes
from .memory import GPUS
from .sft import detect_gpu, make_plan, preflight, read_rows, run_sft
from .spec import PRESETS, ModelSpec
from .wandb_hooks import LOG_MODELS, WANDB_MODES, saved_login, secret, wandb_env, wandb_login_issue, wandb_run


def data_issues(report: Report, limit: int = 10) -> list[Issue]:
    """Day 23's findings as Day 25-style issues, errors first. Its own summary line is not used: it counts only assistant
    tokens as trained, and TRL's default loss covers every token."""
    ranked = sorted(report.issues, key=lambda item: (item.level != "error", item.line))
    found = [Issue(item.level, f"data line {item.line}" if item.line else "data", item.message) for item in ranked[:limit]]
    return found + ([Issue("warning", "data", f"... and {len(ranked) - limit} more")] if len(ranked) > limit else [])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m genai30.lora.train", description="SFT with TRL, from a QLoRA config.")
    parser.add_argument("--data", required=True, help='chat JSONL, one {"messages": [...]} per line (Day 23\'s format)')
    parser.add_argument("--config", help="a Day 25 config JSON; without it, starting settings for the GPU are used")
    parser.add_argument("--model", help="model id or path; overrides the config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="for example lora.rank=16")
    parser.add_argument("--max-steps", type=int, help="stop after this many steps: a quick test before a long run")
    parser.add_argument("--gpu", default="auto", help=f"GiB, one of {', '.join(GPUS)}, or auto to ask torch (the default)")
    shape = parser.add_mutually_exclusive_group()
    shape.add_argument("--shape", choices=sorted(PRESETS, key=lambda key: PRESETS[key].total_params),
                       help="a Llama-style shape, to check the memory")
    shape.add_argument("--hf-config", help="a Hugging Face config.json to take the model's shape from")
    parser.add_argument("--dry-run", action="store_true", help="check everything and print the plan; load nothing")
    group = parser.add_argument_group("Weights & Biases (giving a project, run or entity turns it on)")
    group.add_argument("--wandb-project", help="default genai30-sft")
    group.add_argument("--wandb-run", help="the run's name")
    group.add_argument("--wandb-entity", help="a team or user; the default is your own")
    group.add_argument("--wandb-mode", choices=WANDB_MODES, default="online", help="offline logs to disk to sync later")
    group.add_argument("--wandb-log-model", choices=LOG_MODELS, default="false", help="upload checkpoints, or only the final model")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        spec = PRESETS[args.shape] if args.shape else None
        if args.hf_config:
            with open(args.hf_config, encoding="utf-8") as handle:
                spec = ModelSpec.from_config(json.load(handle))
        gpu = detect_gpu() if args.gpu == "auto" else args.gpu
        changes = parse_changes(args.set)
        train = changes.setdefault("train", {})
        if args.model:
            changes["model"] = args.model
        if args.max_steps:
            train["max_steps"] = args.max_steps
        if args.wandb_project or args.wandb_run or args.wandb_entity:
            train["report_to"] = "wandb"
        config = (QLoRAConfig.load(args.config) if args.config else recommend(gpu, spec)).updated(changes)
        issues = check(config, spec, gpu)
        rows, report, zero = read_rows(args.data)
        env = None
        if config.train.report_to == "wandb":
            env = wandb_env(args.wandb_project or "genai30-sft", entity=args.wandb_entity, mode=args.wandb_mode,
                            log_model=args.wandb_log_model)
            missing = wandb_login_issue(env, bool(secret("WANDB_API_KEY")) or saved_login())
            if missing:  # a dry run only warns: the key may live in the Colab notebook, not on this machine
                issues.append(Issue("warning" if args.dry_run else "error", missing.where, missing.message))
    except (OSError, ValueError, TypeError) as err:  # json.JSONDecodeError is a ValueError
        print(f"failed: {err}", file=sys.stderr)
        return 1
    if not config.model:
        issues.append(Issue("error", "model", "needs a model id or path: pass --model or set it in the config"))
    if config.train.packing:
        issues.append(Issue("warning", "train.packing", "the step count below assumes no packing, so it is a guess"))
    issues += preflight(config, wandb=env is not None, level="warning" if args.dry_run else "error")
    if zero:
        issues.append(Issue("warning", "data", f"{zero} message(s) have weight 0, which is not supported: every message is trained on"))
    issues += data_issues(report)
    for issue in issues:
        print(issue, file=sys.stderr)
    if errors(issues) or not report.ok:
        return 1
    print(summarize(config, spec, gpu))
    print(f"data:      {report.valid} examples, about {report.tokens:,} tokens (estimate); the loss covers every token, user turns too")
    print(make_plan(config, len(rows)).format())
    if env:
        print(f"wandb:     {env['WANDB_MODE']}, project {env['WANDB_PROJECT']}, log_model={env['WANDB_LOG_MODEL']}")
    if args.dry_run:
        print("dry run: nothing was loaded and no GPU was used")
        return 0
    if env and (key := secret("WANDB_API_KEY")):
        os.environ["WANDB_API_KEY"] = key  # a Colab secret becomes the variable that wandb reads
    try:
        with wandb_run(config, env, args.wandb_run) as run:
            result = run_sft(config, rows, run_name=args.wandb_run)
            if run is not None:
                run.summary.update({name: value for name, value in result.items() if name in ("loss", "peak_gib") and value is not None})
    except Exception as err:  # a missing library or model, a CUDA error: say it plainly instead of a traceback
        print(f"failed: {type(err).__name__}: {err}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
