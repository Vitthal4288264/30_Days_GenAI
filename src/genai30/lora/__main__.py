"""Command line: ``python -m genai30.lora --model 8b --rank 16 --gpu t4 --compare``.

Exit code 0 normally, 1 on a usage error or, when ``--gpu`` is given, when the estimate does not fit that GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .memory import BITS, GPUS, OPTIMIZER_BYTES, compare, estimate, format_table
from .spec import PRESETS, ModelSpec


def _gpu_gib(value: str) -> float:
    if value.lower() in GPUS:
        return float(GPUS[value.lower()])
    try:
        gib = float(value)
    except ValueError:
        raise ValueError(f"unknown GPU {value!r}; use a number of GiB or one of {', '.join(GPUS)}") from None
    if gib <= 0:
        raise ValueError("--gpu must be positive")
    return gib


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m genai30.lora",
                                     description="Estimate trainable weights and GPU memory for LoRA and QLoRA.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", choices=sorted(PRESETS, key=lambda name: PRESETS[name].total_params), default="8b",
                        help="a Llama-style shape of about that size")
    source.add_argument("--config", help="a Hugging Face config.json (Llama-style field names)")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--targets", default="attention",
                        help="attention, all-linear, or names such as q_proj,v_proj")
    parser.add_argument("--precision", choices=sorted(BITS), default="nf4", help="how the frozen weights are stored")
    parser.add_argument("--no-double-quant", action="store_true", help="4-bit only: keep the block scales in fp32")
    parser.add_argument("--adapter-dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--optimizer", choices=sorted(OPTIMIZER_BYTES), default="paged_adamw_8bit")
    parser.add_argument("--batch", type=int, default=1, help="sequences per step on one GPU")
    parser.add_argument("--seq", type=int, default=1024, help="tokens per sequence")
    parser.add_argument("--no-checkpointing", action="store_true", help="keep every activation (needs far more memory)")
    parser.add_argument("--no-flash", action="store_true", help="store the seq x seq attention scores")
    parser.add_argument("--gpu", help=f"GiB of GPU memory, or one of: {', '.join(GPUS)}")
    parser.add_argument("--compare", action="store_true", help="also compare a full fine-tune with LoRA at 16, 8 and 4 bits")
    args = parser.parse_args(argv)
    try:
        if args.config:
            with open(args.config, encoding="utf-8") as handle:
                spec = ModelSpec.from_config(json.load(handle))
        else:
            spec = PRESETS[args.model]
        gpu = _gpu_gib(args.gpu) if args.gpu else None
        shape = dict(batch=args.batch, seq=args.seq, checkpointing=not args.no_checkpointing, flash=not args.no_flash)
        result = estimate(spec, rank=args.rank, targets=args.targets, precision=args.precision,
                          double_quant=not args.no_double_quant, adapter_dtype=args.adapter_dtype,
                          optimizer=args.optimizer, **shape)
        print(result.format(gpu))
        if args.compare:
            print("\n" + format_table(compare(spec, rank=args.rank, targets=args.targets, optimizer=args.optimizer, **shape), gpu))
    except (OSError, ValueError) as err:  # json.JSONDecodeError is a ValueError
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0 if gpu is None or result.fits(gpu) else 1


if __name__ == "__main__":
    raise SystemExit(main())
