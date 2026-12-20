"""Offline demo: count LoRA's trainable weights and estimate QLoRA memory. Nothing is downloaded.

The shapes are Llama-style presets that match published parameter counts, plus one made-up config.
Run: python Day-24/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.lora import ALL_LINEAR, ATTENTION, GPUS, PRESETS, ModelSpec, compare, estimate, format_table  # noqa: E402


def main() -> None:
    spec = PRESETS["8b"]
    print("== one matrix: why LoRA is small ==")
    d_in = d_out = spec.hidden
    for rank in (4, 8, 64):
        added = rank * (d_in + d_out)
        print(f"  {d_in}x{d_out} matrix has {d_in * d_out:,} weights; rank {rank} adds {added:,} ({100 * added / (d_in * d_out):.2f}%)")

    print(f"\n== trainable weights on the 8b shape ({spec.total_params:,} in total) ==")
    print(f"  {'rank':>4}  {'attention only':>16}  {'all linear':>16}  {'share of model':>14}")
    for rank in (4, 8, 16, 64, 256):
        small, big = spec.lora_params(rank, ATTENTION), spec.lora_params(rank, ALL_LINEAR)
        print(f"  {rank:>4}  {small:>16,}  {big:>16,}  {100 * big / spec.total_params:>13.2f}%")

    print("\n== the same job on 16 GiB and 24 GiB GPUs (8b, rank 16, batch 1, 1024 tokens) ==")
    rows = compare(spec, rank=16)
    for name in ("t4", "l4"):
        print(f"\n{name} = {GPUS[name]} GiB")
        print(format_table(rows, GPUS[name]))

    print("\n== what moves the QLoRA total (8b, rank 16) ==")
    base = estimate(spec, rank=16)
    print(f"  baseline                    {base.total_gib:6.2f} GiB")
    for label, change in [("batch 8", dict(batch=8)), ("4096 tokens", dict(seq=4096)),
                          ("no gradient checkpointing", dict(checkpointing=False)),
                          ("rank 256, all linear", dict(rank=256, targets=ALL_LINEAR)),
                          ("32-bit AdamW (not 8-bit)", dict(optimizer="paged_adamw_32bit"))]:
        total = estimate(spec, **{"rank": 16, **change}).total_gib
        print(f"  {label:<27} {total:6.2f} GiB  ({total - base.total_gib:+.2f})")

    print("\n== a config you paste in (made up, small) ==")
    mine = ModelSpec.from_config({"hidden_size": 1024, "num_hidden_layers": 12, "num_attention_heads": 16,
                                  "num_key_value_heads": 4, "intermediate_size": 4096, "vocab_size": 32000})
    print(estimate(mine, rank=8, targets="q_proj,v_proj").format(8))


if __name__ == "__main__":
    main()
