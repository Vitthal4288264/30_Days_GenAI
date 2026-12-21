"""Offline demo: build a QLoRA config, see the arguments it gives the real libraries, and watch the checker work.

Nothing is downloaded and no GPU is used; the memory figures are Day 24's formulas.
Run: python Day-25/demo.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.lora import PRESETS, QLoRAConfig, check, recommend, summarize  # noqa: E402


def show(title: str, issues) -> None:
    print(f"\n== {title} ==")
    print("\n".join(f"  {issue}" for issue in issues) or "  no problems")


def main() -> None:
    spec = PRESETS["8b"]
    print("== a starting config for an 8B model on a free Colab T4 (16 GiB) ==")
    config = recommend("t4", spec, model="path/or/id-of-your-base-model", lora={"rank": 16})
    print(summarize(config, spec, "t4"))

    print("\n== the keyword arguments it hands to the real classes ==")
    for name, kwargs in (("BitsAndBytesConfig", config.quant.bnb_kwargs()), ("LoraConfig", config.lora.peft_kwargs()),
                         ("SFTConfig", config.train.sft_kwargs())):
        print(f"{name}(**{json.dumps(kwargs)})")

    show("the same config checked against the T4", check(config, spec, "t4"))
    show("the A100-ready defaults on a T4 (bf16 is not native there)", check(QLoRAConfig(), spec, "t4"))
    show("70B on the same T4", check(recommend("t4", PRESETS["70b"]), PRESETS["70b"], "t4"))

    print("\n== five mistakes in one file, all reported in one pass ==")
    broken = config.updated({"lora": {"rank": 0, "dropout": 1.5}, "train": {"optimizer": "sgd", "max_steps": 0},
                             "quant": {"compute_dtype": "bf16"}})
    for issue in check(broken, spec, "t4"):
        print(f"  {issue}")

    print("\n== things that run but probably are not what you meant ==")
    sloppy = config.updated({"train": {"lr_scheduler": "constant", "learning_rate": 2e-6, "max_steps": 300, "epochs": 3}})
    for issue in check(sloppy, spec, "t4"):
        print(f"  {issue}")


if __name__ == "__main__":
    main()
