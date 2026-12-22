"""Day 25: a QLoRA training config as plain data. Standard library only; the real libraries load lazily.

One run needs three groups of settings: how the frozen model is stored (``Quantization``, which becomes
``BitsAndBytesConfig``), the adapter (``Lora``, which becomes peft's ``LoraConfig``) and the trainer (``Training``,
which becomes TRL's ``SFTConfig``). ``QLoRAConfig`` holds all three, round-trips through JSON, and renders the keyword
arguments for the real classes. ``check.py`` finds mistakes in it before a GPU is rented.

The defaults are the QLoRA paper's where it gave a value (NF4 with double quantization, bf16 compute, r=64, alpha=16,
learning rate 2e-4, batch 16, max grad norm 0.3, a constant schedule, a paged optimizer). The rest are my choices.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .memory import GPUS
from .spec import ALL_LINEAR, ModelSpec, resolve_targets

QUANT_TYPES = ("nf4", "fp4")
COMPUTE_DTYPES = ("bfloat16", "float16", "float32")
BIAS = ("none", "all", "lora_only")
SCHEDULERS = ("linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup")
REPORTERS = ("none", "wandb", "tensorboard")
PRECISIONS = ("bf16", "fp16")  # mixed precision for the training step itself
NO_BF16 = ("t4",)  # GPUs in Day 24's table without native bfloat16 (Turing); the others are Ampere or newer


@dataclass(frozen=True)
class Quantization:
    """How the frozen base model is stored. ``quant_type`` and ``double_quant`` apply to 4-bit only."""

    bits: int = 4  # 4 is QLoRA, 8 is int8, 16 means no quantization (plain LoRA)
    quant_type: str = "nf4"
    double_quant: bool = True  # also quantize the per-block scales; saves about 0.37 bit per weight
    compute_dtype: str = "bfloat16"  # the dtype the dequantized matrix multiplies run in

    @property
    def precision(self) -> str:
        """The name Day 24's memory estimate uses for the stored weights. Call it on a checked config."""
        if self.bits == 4:
            return self.quant_type
        return "int8" if self.bits == 8 else {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}[self.compute_dtype]

    def bnb_kwargs(self) -> dict[str, Any]:
        """Arguments for ``transformers.BitsAndBytesConfig``; empty when nothing is quantized."""
        if self.bits == 16:
            return {}
        if self.bits == 8:
            return {"load_in_8bit": True}
        if self.bits != 4:
            raise ValueError(f"bits must be 4, 8 or 16, not {self.bits}")
        return {"load_in_4bit": True, "bnb_4bit_quant_type": self.quant_type,
                "bnb_4bit_use_double_quant": self.double_quant, "bnb_4bit_compute_dtype": self.compute_dtype}


@dataclass(frozen=True)
class Lora:
    rank: int = 64
    alpha: int = 16  # the adapter's output is scaled by alpha / rank
    dropout: float = 0.1
    targets: tuple[str, ...] = ALL_LINEAR
    bias: str = "none"

    @property
    def scale(self) -> float:
        return self.alpha / self.rank if self.rank else 0.0

    def peft_kwargs(self) -> dict[str, Any]:
        """Arguments for ``peft.LoraConfig``."""
        return {"r": self.rank, "lora_alpha": self.alpha, "lora_dropout": self.dropout,
                "target_modules": list(self.targets), "bias": self.bias, "task_type": "CAUSAL_LM"}


@dataclass(frozen=True)
class Training:
    output_dir: str = "outputs/qlora"
    epochs: float = 1.0
    max_steps: int = -1  # when above 0 it wins over epochs
    batch_size: int = 1  # sequences per GPU per step
    grad_accum: int = 16
    learning_rate: float = 2e-4
    lr_scheduler: str = "constant_with_warmup"
    warmup_steps: int = 10  # a step count works in every transformers version; warmup_ratio was removed in v5
    weight_decay: float = 0.0
    max_grad_norm: float = 0.3
    optimizer: str = "paged_adamw_32bit"
    max_length: int = 1024  # tokens per sequence; longer ones are cut
    packing: bool = False
    gradient_checkpointing: bool = True
    precision: str = "bf16"
    seed: int = 42
    logging_steps: int = 10
    save_steps: int = 200
    report_to: str = "none"

    @property
    def effective_batch(self) -> int:
        return self.batch_size * self.grad_accum

    def sft_kwargs(self) -> dict[str, Any]:
        """Arguments for ``trl.SFTConfig`` (TRL 0.19 or newer, where the length is ``max_length``)."""
        kwargs = {"output_dir": self.output_dir, "num_train_epochs": self.epochs, "max_steps": self.max_steps,
                  "per_device_train_batch_size": self.batch_size, "gradient_accumulation_steps": self.grad_accum,
                  "learning_rate": self.learning_rate, "lr_scheduler_type": self.lr_scheduler,
                  "warmup_steps": self.warmup_steps, "weight_decay": self.weight_decay,
                  "max_grad_norm": self.max_grad_norm, "optim": self.optimizer, "max_length": self.max_length,
                  "packing": self.packing, "gradient_checkpointing": self.gradient_checkpointing,
                  "bf16": self.precision == "bf16", "fp16": self.precision == "fp16", "seed": self.seed,
                  "logging_steps": self.logging_steps, "save_steps": self.save_steps, "report_to": self.report_to}
        if self.gradient_checkpointing:
            kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}  # avoids torch's reentrant warning
        return kwargs


def _section(cls, data: Any, name: str):
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be an object, not {type(data).__name__}")
    known = [item.name for item in fields(cls)]
    extra = sorted(set(data) - set(known))
    if extra:
        raise ValueError(f"unknown {name} setting(s): {', '.join(extra)}; known: {', '.join(known)}")
    values = dict(data)
    if "targets" in values:
        names = values["targets"]
        if not isinstance(names, (str, list, tuple)) or not all(isinstance(item, str) for item in names):
            raise ValueError("lora.targets must be a string or a list of names")
        values["targets"] = resolve_targets(names)
    return cls(**values)


@dataclass(frozen=True)
class QLoRAConfig:
    model: str = ""  # a model id or path for the training script; left empty because it is yours to choose
    quant: Quantization = field(default_factory=Quantization)
    lora: Lora = field(default_factory=Lora)
    train: Training = field(default_factory=Training)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["lora"]["targets"] = list(self.lora.targets)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QLoRAConfig":
        """Strict: an unknown key is an error, so a typo cannot silently fall back to a default."""
        if not isinstance(data, dict):
            raise ValueError("a config must be a JSON object")
        extra = sorted(set(data) - {"model", "quant", "lora", "train"})
        if extra:
            raise ValueError(f"unknown setting(s): {', '.join(extra)}; known: model, quant, lora, train")
        return cls(model=data.get("model", ""), quant=_section(Quantization, data.get("quant", {}), "quant"),
                   lora=_section(Lora, data.get("lora", {}), "lora"), train=_section(Training, data.get("train", {}), "train"))

    def updated(self, changes: dict[str, Any]) -> "QLoRAConfig":
        """A copy with ``{"lora": {"rank": 32}, "model": "x"}`` applied. Unknown names raise ValueError."""
        data = self.to_dict()
        for key, value in changes.items():
            data[key] = {**data[key], **value} if isinstance(value, dict) and isinstance(data.get(key), dict) else value
        return QLoRAConfig.from_dict(data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "QLoRAConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def build_objects(self) -> dict[str, Any]:
        """The real ``BitsAndBytesConfig`` (when quantizing), ``LoraConfig`` and ``SFTConfig``. Needs the qlora extra."""
        from peft import LoraConfig
        from trl import SFTConfig

        objects: dict[str, Any] = {"lora": LoraConfig(**self.lora.peft_kwargs()), "sft": SFTConfig(**self.train.sft_kwargs())}
        if self.quant.bits != 16:
            from transformers import BitsAndBytesConfig

            objects["quantization"] = BitsAndBytesConfig(**self.quant.bnb_kwargs())
        return objects


def resolve_gpu(value: str | float) -> tuple[str | None, float]:
    """``"t4"`` or ``16`` to ``(name or None, GiB)``."""
    if isinstance(value, str) and value.lower() in GPUS:
        return value.lower(), float(GPUS[value.lower()])
    try:
        gib = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"unknown GPU {value!r}; use a number of GiB or one of {', '.join(GPUS)}") from None
    if gib <= 0:
        raise ValueError("GPU memory must be positive")
    return None, gib


def recommend(gpu: str | float | None = None, spec: ModelSpec | None = None, *, model: str = "", **changes: Any) -> QLoRAConfig:
    """Starting settings: the paper's choices, with the precision picked for the GPU and the model's size.

    A GPU without bfloat16 (the T4) gets float16. A model of 30B weights or more gets the paper's lower learning rate
    (1e-4) and dropout (0.05). ``changes`` are applied last, in the form ``updated`` takes.
    """
    name = resolve_gpu(gpu)[0] if gpu is not None else None
    half = name in NO_BF16
    big = spec is not None and spec.total_params >= 30e9
    config = QLoRAConfig(model=model, quant=Quantization(compute_dtype="float16" if half else "bfloat16"),
                         lora=Lora(dropout=0.05 if big else 0.1),
                         train=Training(learning_rate=1e-4 if big else 2e-4, precision="fp16" if half else "bf16"))
    return config.updated(changes) if changes else config
