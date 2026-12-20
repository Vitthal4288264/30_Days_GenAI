"""Day 24: how much GPU memory does a LoRA, QLoRA or full fine-tune need? Standard library only.

Every number comes from a formula, not a measurement, and none was checked against a real training run. It leaves
out the CUDA context, fragmentation and library overhead (about a GiB), so measure on your GPU before you plan
around the last gigabyte.
The parts: frozen weights, adapter weights, their gradients, optimizer state, activations and the output logits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .spec import ATTENTION, ModelSpec

GIB = 1024 ** 3
BITS = {"fp32": 32, "bf16": 16, "fp16": 16, "int8": 8, "nf4": 4, "fp4": 4}
# Bytes of optimizer state per trained weight (Hugging Face `optim` names). Adam keeps two fp32 numbers per weight,
# the 8-bit versions keep one byte each. "paged" only means the state can spill to CPU memory.
OPTIMIZER_BYTES = {"adamw_torch": 8, "paged_adamw_32bit": 8, "adamw_bnb_8bit": 2, "paged_adamw_8bit": 2}
ADAPTER_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2}
# Nominal VRAM in GiB. Real usable memory is a little lower.
GPUS = {"t4": 16, "l4": 24, "a10": 24, "rtx4090": 24, "a100-40": 40, "a100-80": 80, "h100": 80}


def weight_bits(precision: str, *, double_quant: bool = True, block: int = 64) -> float:
    """Bits stored per frozen weight. 4-bit formats also keep a scale per block of weights.

    One fp32 scale per 64 weights costs 0.5 bit each. Double quantization stores those scales in 8 bits with a
    second-level fp32 constant per 256 scales, which costs about 0.127 bit each (the QLoRA paper's numbers).
    """
    if precision not in BITS:
        raise ValueError(f"unknown precision {precision!r}; choose from {', '.join(BITS)}")
    if precision in ("nf4", "fp4"):
        return 4 + (8 / block + 32 / (block * 256) if double_quant else 32 / block)
    return float(BITS[precision])


def activation_bytes(spec: ModelSpec, batch: int, seq: int, *, checkpointing: bool = True, flash: bool = True) -> float:
    """Rough memory for the activations kept for the backward pass, with 16-bit activations.

    Per layer: batch x seq x hidden x (34 + 5 x heads x seq / hidden), after Korthikanti et al. Flash attention never
    stores the seq x seq part. Gradient checkpointing keeps only each layer's input and redoes one layer at a time.
    """
    tokens = batch * seq * spec.hidden
    one_layer = tokens * (34 + (0 if flash else 5 * spec.heads * seq / spec.hidden))
    return spec.layers * 2 * tokens + one_layer if checkpointing else spec.layers * one_layer


@dataclass(frozen=True)
class Estimate:
    label: str
    total_params: int
    trainable: int
    weights: float  # bytes, from here on
    adapters: float
    gradients: float
    optimizer: float
    activations: float
    logits: float

    PARTS = ("weights", "adapters", "gradients", "optimizer", "activations", "logits")

    @property
    def total_gib(self) -> float:
        return sum(getattr(self, part) for part in self.PARTS) / GIB

    @property
    def trainable_percent(self) -> float:
        return 100 * self.trainable / self.total_params

    def fits(self, gpu_gib: float, reserve_gib: float = 1.0) -> bool:
        """True when the estimate plus a reserve for the CUDA context fits in ``gpu_gib``."""
        return self.total_gib + reserve_gib <= gpu_gib

    def format(self, gpu_gib: float | None = None) -> str:
        lines = [f"{self.label}: {self.total_params / 1e9:.2f}B weights, {self.trainable:,} trained "
                 f"({self.trainable_percent:.3g}%)"]
        lines += [f"  {part:<11}{getattr(self, part) / GIB:>9.2f} GiB" for part in self.PARTS]
        lines.append(f"  {'total':<11}{self.total_gib:>9.2f} GiB")
        if gpu_gib is not None:
            lines.append(f"  {'fits' if self.fits(gpu_gib) else 'does not fit'} in {gpu_gib:g} GiB (1 GiB kept in reserve)")
        return "\n".join(lines)


def _check(batch: int, seq: int, optimizer: str, adapter_dtype: str = "fp32") -> None:
    if adapter_dtype not in ADAPTER_BYTES:
        raise ValueError(f"adapter_dtype must be one of {', '.join(ADAPTER_BYTES)}, not {adapter_dtype!r}")
    if batch < 1 or seq < 1:
        raise ValueError("batch and seq must be at least 1")
    if optimizer not in OPTIMIZER_BYTES:
        raise ValueError(f"unknown optimizer {optimizer!r}; choose from {', '.join(OPTIMIZER_BYTES)}")


def estimate(spec: ModelSpec, *, rank: int = 8, targets=ATTENTION, precision: str = "nf4", double_quant: bool = True,
             adapter_dtype: str = "fp32", optimizer: str = "paged_adamw_8bit", batch: int = 1, seq: int = 1024,
             checkpointing: bool = True, flash: bool = True) -> Estimate:
    """LoRA on frozen weights stored as ``precision``. 4-bit (``nf4``) is QLoRA.

    Only the attention and MLP matrices are quantized. Embeddings, the output layer and the norms stay 16-bit.
    The adapters are often kept in fp32, so that is the default; ``adapter_dtype="bf16"`` halves them.
    """
    _check(batch, seq, optimizer, adapter_dtype)
    trainable = spec.lora_params(rank, targets)
    kept = 4 if precision == "fp32" else 2
    weights = (spec.linear_params * weight_bits(precision, double_quant=double_quant) / 8
               + (spec.total_params - spec.linear_params) * kept)
    adapter_bytes = ADAPTER_BYTES[adapter_dtype]
    kind = "QLoRA" if precision in ("nf4", "fp4") else "LoRA"
    return Estimate(f"{kind} {precision} r={rank}", spec.total_params, trainable, weights, trainable * adapter_bytes,
                    trainable * adapter_bytes, trainable * OPTIMIZER_BYTES[optimizer],
                    activation_bytes(spec, batch, seq, checkpointing=checkpointing, flash=flash),
                    batch * seq * spec.vocab * 8)


def full_finetune(spec: ModelSpec, *, precision: str = "fp32", optimizer: str = "adamw_torch", batch: int = 1,
                  seq: int = 1024, checkpointing: bool = True, flash: bool = True) -> Estimate:
    """Train every weight. With fp32 weights and AdamW that is 4 + 4 + 8 = 16 bytes per weight before activations."""
    _check(batch, seq, optimizer)
    if precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("a full fine-tune keeps its weights in fp32, bf16 or fp16")
    each = BITS[precision] / 8
    n = spec.total_params
    return Estimate(f"full fine-tune {precision}", n, n, n * each, 0.0, n * each, n * OPTIMIZER_BYTES[optimizer],
                    activation_bytes(spec, batch, seq, checkpointing=checkpointing, flash=flash),
                    batch * seq * spec.vocab * 8)


def compare(spec: ModelSpec, *, rank: int = 8, targets=ATTENTION, optimizer: str = "paged_adamw_8bit", **shared) -> list[Estimate]:
    """A full fine-tune, then LoRA on bf16, int8 and nf4 weights. ``shared``: batch, seq, checkpointing, flash."""
    return [full_finetune(spec, **shared)] + [
        estimate(spec, rank=rank, targets=targets, precision=precision, optimizer=optimizer, **shared)
        for precision in ("bf16", "int8", "nf4")]


def format_table(estimates: Sequence[Estimate], gpu_gib: float | None = None) -> str:
    head = f"{'setup':<26}{'trained':>14}{'weights':>10}{'training':>10}{'total':>10}" + ("  fits" if gpu_gib else "")
    rows = [head]
    for item in estimates:
        training = (item.adapters + item.gradients + item.optimizer + item.activations + item.logits) / GIB
        row = f"{item.label:<26}{item.trainable:>14,}{item.weights / GIB:>10.2f}{training:>10.2f}{item.total_gib:>10.2f}"
        rows.append(row + (f"  {'yes' if item.fits(gpu_gib) else 'no'}" if gpu_gib else ""))
    return "\n".join(rows) + "\n(GiB; weights = frozen model, training = adapters, gradients, optimizer, activations, logits)"
