"""Day 26: supervised fine-tuning with TRL, from a Day 25 config. The plan and the data reading are standard library only.

``make_plan`` counts the optimizer steps a run will take, ``read_rows`` turns a Day 23 chat JSONL into the rows TRL reads,
and ``run_sft`` trains and saves the LoRA adapter. torch, transformers, peft, trl and datasets are imported inside the
functions that need them, so the rest works on a laptop with none of them installed.
"""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..finetune.validate import Report, validate_file
from .check import Issue
from .config import QLoRAConfig


@dataclass(frozen=True)
class Plan:
    examples: int
    steps_per_epoch: int
    total_steps: int
    tokens_per_step: int  # an upper bound: every sequence in the step filled to max_length

    def format(self) -> str:
        return (f"plan:      {self.examples} examples, {self.steps_per_epoch} steps per epoch, {self.total_steps} steps in "
                f"all, up to {self.tokens_per_step:,} tokens per step")


def make_plan(config: QLoRAConfig, examples: int) -> Plan:
    """The optimizer steps one process takes, counted the way the Hugging Face Trainer counts them. Packing is not modelled."""
    t = config.train
    per_epoch = max(math.ceil(math.ceil(examples / t.batch_size) / t.grad_accum), 1)
    total = t.max_steps if t.max_steps > 0 else math.ceil(t.epochs * per_epoch)
    return Plan(examples, per_epoch, total, t.effective_batch * t.max_length)


def read_rows(path: str | Path) -> tuple[list[dict], Report, int]:
    """``(rows, report, zero_weight)``. A row keeps only role and content, which is all TRL reads: ``weight`` is dropped,
    and ``zero_weight`` counts the messages that asked for 0. ``rows`` is empty when the file has errors."""
    report = validate_file(path, min_examples=1)
    rows: list[dict] = []
    zero = 0
    if report.ok:
        with open(path, encoding="utf-8-sig") as handle:
            for line in filter(str.strip, handle):
                messages = json.loads(line)["messages"]
                zero += sum(message.get("weight") == 0 for message in messages)
                rows.append({"messages": [{"role": m["role"], "content": m["content"]} for m in messages]})
    return rows, report, zero


def detect_gpu() -> str | float | None:
    """``"t4"`` or the GiB of the first CUDA device, in the form Day 25 takes. None without torch or a GPU."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
    except ImportError:
        return None
    return "t4" if "t4" in props.name.lower() else round(props.total_memory / 2**30, 1)


def preflight(config: QLoRAConfig, *, wandb: bool = False, level: str = "error") -> list[Issue]:
    """What a real run needs on this machine and does not find: libraries, and a GPU for 4-bit or 8-bit loading. The
    paged and 8-bit optimizers need bitsandbytes too, which the Trainer only reports at the first step, after the model
    has loaded. A dry run passes ``level="warning"``: the machine it runs on may not be the one that trains."""
    needed = ["torch", "transformers", "peft", "trl", "datasets"]
    if config.quant.bits != 16 or config.train.optimizer != "adamw_torch":
        needed.append("bitsandbytes")
    if wandb:
        needed.append("wandb")
    missing = [name for name in needed if importlib.util.find_spec(name) is None]
    issues = [Issue(level, "libraries", f"not installed: {', '.join(missing)}; pip install {' '.join(missing)}")] if missing else []
    if config.quant.bits != 16 and detect_gpu() is None:
        issues.append(Issue(level, "gpu", "4-bit and 8-bit loading need a CUDA GPU, and none was found"))
    return issues


def load_tokenizer(config: QLoRAConfig):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model)
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(f"{config.model} has no chat template, which the messages format needs; use an instruct model")
    return tokenizer


def load_model(config: QLoRAConfig):
    """The base model, quantized as the config says. 4-bit and 8-bit need a CUDA GPU and bitsandbytes."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs: dict[str, Any] = {"dtype": getattr(torch, config.quant.compute_dtype)}
    if config.quant.bits != 16:
        kwargs["quantization_config"] = BitsAndBytesConfig(**config.quant.bnb_kwargs())
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    return AutoModelForCausalLM.from_pretrained(config.model, **kwargs)


def run_sft(config: QLoRAConfig, rows: list[dict], *, run_name: str | None = None, model: Any = None,
            tokenizer: Any = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train and save the adapter to ``<output_dir>/adapter``. Pass ``model`` and ``tokenizer`` to skip the download;
    ``overrides`` are extra ``SFTConfig`` arguments. The settings are built before the model is loaded, so a bad one
    (bf16 on a GPU without it, say) fails in seconds and not after the download."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    if tokenizer is None:
        tokenizer = load_tokenizer(config)
    named = {"run_name": run_name} if run_name else {}
    args = SFTConfig(**{**config.train.sft_kwargs(), **named, **(overrides or {})})
    trainer = SFTTrainer(model=load_model(config) if model is None else model, args=args,
                         train_dataset=Dataset.from_list(rows), processing_class=tokenizer,
                         peft_config=LoraConfig(**config.lora.peft_kwargs()))
    result = trainer.train()
    adapter = str(Path(config.train.output_dir) / "adapter")
    trainer.save_model(adapter)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    return {"steps": trainer.state.global_step, "loss": result.training_loss, "adapter": adapter, "peak_gib": peak}
