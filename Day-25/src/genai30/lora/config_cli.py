"""Command line: build and check a QLoRA config.

    python -m genai30.lora.config_cli new --gpu t4 --shape 8b --set lora.rank=16 --out qlora.json
    python -m genai30.lora.config_cli check qlora.json --gpu t4 --shape 8b

The JSON (or the summary and any problems) is the output. Problems go to stderr. Exit code 0 when there is no error
(warnings are allowed), 1 on an error or a usage mistake, so a script can stop before it launches a job.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .check import check, errors, summarize
from .config import QLoRAConfig, recommend
from .memory import GPUS
from .spec import PRESETS, ModelSpec


def parse_changes(items: Sequence[str]) -> dict:
    """``["lora.rank=32", "train.optimizer=paged_adamw_8bit", "model=./base"]`` to ``{"lora": {"rank": 32}, ...}``.

    A value is read as JSON when it parses (numbers, true, lists) and kept as text otherwise.
    """
    changes: dict = {}
    for item in items:
        key, sep, raw = item.partition("=")
        parts = key.split(".")
        if not sep or len(parts) > 2 or not all(parts):
            raise ValueError(f"--set expects section.key=value or model=value, got {item!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        if len(parts) == 1:
            changes[key] = value
        elif isinstance(changes.setdefault(parts[0], {}), dict):
            changes[parts[0]][parts[1]] = value
        else:
            raise ValueError(f"--set gives {parts[0]!r} both as a whole and as a section")
    return changes


def _report(issues, config: QLoRAConfig, spec, gpu) -> int:
    for issue in issues:
        print(issue, file=sys.stderr)
    if errors(issues):
        return 1
    print(summarize(config, spec, gpu), file=sys.stderr)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m genai30.lora.config_cli", description="Build and check a QLoRA config.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("new", "write a starting config as JSON"), ("check", "check a config file")):
        sub = commands.add_parser(name, help=text)
        if name == "check":
            sub.add_argument("path", help="a config JSON file")
        sub.add_argument("--gpu", help=f"GiB of GPU memory, or one of: {', '.join(GPUS)}")
        shape = sub.add_mutually_exclusive_group()
        shape.add_argument("--shape", choices=sorted(PRESETS, key=lambda key: PRESETS[key].total_params),
                           help="a Llama-style model shape, to check the targets and the memory")
        shape.add_argument("--hf-config", help="a Hugging Face config.json to take the shape from")
        if name == "new":
            sub.add_argument("--model", default="", help="model id or path to put in the config")
            sub.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="for example lora.rank=16")
            sub.add_argument("--out", help="write the JSON here instead of printing it")
    args = parser.parse_args(argv)
    try:
        spec = PRESETS[args.shape] if args.shape else None
        if args.hf_config:
            with open(args.hf_config, encoding="utf-8") as handle:
                spec = ModelSpec.from_config(json.load(handle))
        if args.command == "new":
            changes = parse_changes(args.set)
            config = recommend(args.gpu, spec, model=changes.pop("model", args.model), **changes)
        else:
            config = QLoRAConfig.load(args.path)
        issues = check(config, spec, args.gpu)
    except (OSError, ValueError, TypeError) as err:  # json.JSONDecodeError is a ValueError
        print(f"failed: {err}", file=sys.stderr)
        return 1
    status = _report(issues, config, spec, args.gpu)
    if args.command == "new" and status == 0:
        if args.out:
            config.save(args.out)
            print(f"wrote {args.out}", file=sys.stderr)
        else:
            print(json.dumps(config.to_dict(), indent=2))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
