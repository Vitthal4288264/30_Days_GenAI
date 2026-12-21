"""Day 25: find mistakes in a QLoRA config before a GPU is rented. Standard library only.

``check`` returns every problem at once: errors (the run would fail or mean nothing) and warnings (it runs, but
probably not as intended). Pass a ``ModelSpec`` to check the target modules against the model and, with a GPU as well,
to see whether the job fits, using Day 24's memory formulas. The thresholds behind the warnings are rules of thumb.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from .config import (BIAS, COMPUTE_DTYPES, NO_BF16, PRECISIONS, QUANT_TYPES, REPORTERS, SCHEDULERS, QLoRAConfig,
                     resolve_gpu)
from .memory import OPTIMIZER_BYTES, estimate
from .spec import ALL_LINEAR, ModelSpec

_TYPES = {"int": int, "float": (int, float), "bool": bool, "str": str}


@dataclass(frozen=True)
class Issue:
    level: str  # "error" or "warning"
    where: str  # for example "lora.rank"
    message: str

    def __str__(self) -> str:
        return f"{self.level}: {self.where}: {self.message}"


def errors(issues: list[Issue]) -> list[Issue]:
    return [item for item in issues if item.level == "error"]


def _type_issues(config: QLoRAConfig) -> list[Issue]:
    """Wrong JSON types (a rank of "8", a true where a number goes). ``from_dict`` leaves these for here."""
    found = []
    for prefix, section in (("", config), ("quant.", config.quant), ("lora.", config.lora), ("train.", config.train)):
        for item in fields(section):
            expected, value = _TYPES.get(item.type), getattr(section, item.name)
            if expected is None:  # the nested sections and the targets tuple
                continue
            if (isinstance(value, bool) and item.type != "bool") or not isinstance(value, expected):
                found.append(Issue("error", prefix + item.name, f"must be {item.type}, not {type(value).__name__}"))
            elif isinstance(value, float) and not math.isfinite(value):
                found.append(Issue("error", prefix + item.name, "must be a finite number"))
    return found


def check(config: QLoRAConfig, spec: ModelSpec | None = None, gpu: str | float | None = None,
          reserve_gib: float = 1.0) -> list[Issue]:
    """Every problem with ``config``. An unknown ``gpu`` raises ValueError, since that is a usage mistake."""
    issues = _type_issues(config)
    if issues:
        return issues  # the checks below assume the right types
    q, lora, t = config.quant, config.lora, config.train
    name, gib = resolve_gpu(gpu) if gpu is not None else (None, None)

    def error(where: str, message: str) -> None:
        issues.append(Issue("error", where, message))

    def warn(where: str, message: str) -> None:
        issues.append(Issue("warning", where, message))

    def one_of(where: str, value: str, allowed: tuple[str, ...]) -> None:
        if value not in allowed:
            error(where, f"{value!r} is not one of {', '.join(allowed)}")

    if q.bits not in (4, 8, 16):
        error("quant.bits", f"must be 4, 8 or 16, not {q.bits}")
    one_of("quant.quant_type", q.quant_type, QUANT_TYPES)
    one_of("quant.compute_dtype", q.compute_dtype, COMPUTE_DTYPES)
    one_of("lora.bias", lora.bias, BIAS)
    one_of("train.lr_scheduler", t.lr_scheduler, SCHEDULERS)
    one_of("train.precision", t.precision, PRECISIONS)
    one_of("train.report_to", t.report_to, REPORTERS)
    one_of("train.optimizer", t.optimizer, tuple(OPTIMIZER_BYTES))

    for where, value, low in (("lora.rank", lora.rank, 1), ("lora.alpha", lora.alpha, 1), ("train.batch_size", t.batch_size, 1),
                              ("train.grad_accum", t.grad_accum, 1), ("train.max_length", t.max_length, 1),
                              ("train.logging_steps", t.logging_steps, 1), ("train.save_steps", t.save_steps, 1),
                              ("train.warmup_steps", t.warmup_steps, 0), ("train.weight_decay", t.weight_decay, 0)):
        if value < low:
            error(where, f"must be at least {low}")
    for where, value in (("train.learning_rate", t.learning_rate), ("train.max_grad_norm", t.max_grad_norm)):
        if value <= 0:
            error(where, "must be above 0")
    if not 0 <= lora.dropout < 1:
        error("lora.dropout", "must be at least 0 and below 1")
    if not t.output_dir.strip():
        error("train.output_dir", "must not be empty")
    targets_ok = False
    if not isinstance(lora.targets, (tuple, list)) or not lora.targets or not all(isinstance(n, str) for n in lora.targets):
        error("lora.targets", "needs a list of module names")
    else:
        unknown = [n for n in lora.targets if n not in ALL_LINEAR]
        targets_ok = not unknown
        if unknown:
            error("lora.targets", f"unknown module(s) {', '.join(unknown)}; choose from {', '.join(ALL_LINEAR)}")
    if t.max_steps == 0 or t.max_steps < -1:
        error("train.max_steps", "use -1 to train by epochs, or a positive number of steps")
    elif t.max_steps == -1 and t.epochs <= 0:
        error("train.epochs", "must be above 0 when max_steps is -1")
    elif t.max_steps > 0 and t.epochs != 1.0:
        warn("train.epochs", f"ignored, because max_steps={t.max_steps} wins")

    if q.bits == 4 and q.compute_dtype == "float32":
        warn("quant.compute_dtype", "float32 compute is slower and uses more memory than bfloat16 or float16")
    if t.lr_scheduler == "constant" and t.warmup_steps > 0:
        warn("train.lr_scheduler", "'constant' ignores warmup_steps; use 'constant_with_warmup' or set warmup_steps to 0")
    half = {"bfloat16": "bf16", "float16": "fp16"}.get(q.compute_dtype)
    if half and t.precision in PRECISIONS and half != t.precision:
        warn("train.precision", f"training in {t.precision} but quant.compute_dtype is {q.compute_dtype}; keep them matched")
    if name in NO_BF16:
        for where, bf16 in (("train.precision", t.precision == "bf16"), ("quant.compute_dtype", q.compute_dtype == "bfloat16")):
            if bf16:
                warn(where, f"the {name.upper()} has no native bfloat16, so this will fail or run very slowly; use float16 (fp16)")
    if 0 < t.learning_rate < 1e-5 or t.learning_rate > 1e-3:
        warn("train.learning_rate", f"{t.learning_rate:g} is unusual for LoRA; the QLoRA paper used 2e-4 (up to 13B) and 1e-4")

    if spec is not None:
        if targets_ok:
            try:
                spec.lora_params(max(lora.rank, 1), lora.targets)
            except ValueError as err:  # for example a model with no gate_proj
                error("lora.targets", str(err))
        if gib is not None and not errors(issues):
            result = estimate(spec, rank=lora.rank, targets=lora.targets, precision=q.precision, double_quant=q.double_quant,
                              optimizer=t.optimizer, batch=t.batch_size, seq=t.max_length, checkpointing=t.gradient_checkpointing)
            if not result.fits(gib, reserve_gib):
                error("memory", f"needs about {result.total_gib:.1f} GiB plus {reserve_gib:g} GiB reserve but the GPU has "
                                f"{gib:g} GiB; lower train.batch_size, train.max_length or lora.rank, or quantize more")
    return issues


def summarize(config: QLoRAConfig, spec: ModelSpec | None = None, gpu: str | float | None = None) -> str:
    """A few plain lines about a config that has no errors."""
    q, lora, t = config.quant, config.lora, config.train
    base = {4: f"4-bit {q.quant_type}" + (" with double quantization" if q.double_quant else ""), 8: "8-bit int8"}.get(q.bits, "not quantized")
    lines = [f"model:     {config.model or '(not set)'}", f"base:      {base}, compute in {q.compute_dtype}",
             f"adapter:   rank {lora.rank}, alpha {lora.alpha} (scale {lora.scale:g}), dropout {lora.dropout:g}, on {', '.join(lora.targets)}",
             f"batch:     {t.batch_size} x {t.grad_accum} accumulation = {t.effective_batch} sequences per step, "
             f"up to {t.effective_batch * t.max_length:,} tokens"]
    if spec is not None:
        trained = spec.lora_params(lora.rank, lora.targets)
        lines.append(f"trained:   {trained:,} weights, {100 * trained / spec.total_params:.3g}% of {spec.total_params:,}")
        result = estimate(spec, rank=lora.rank, targets=lora.targets, precision=q.precision, double_quant=q.double_quant,
                          optimizer=t.optimizer, batch=t.batch_size, seq=t.max_length, checkpointing=t.gradient_checkpointing)
        fit = ""
        if gpu is not None:
            gib = resolve_gpu(gpu)[1]
            fit = f", {'fits' if result.fits(gib) else 'does not fit'} in {gib:g} GiB"
        lines.append(f"memory:    about {result.total_gib:.1f} GiB{fit}")
    return "\n".join(lines)
