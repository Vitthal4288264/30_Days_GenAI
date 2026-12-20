"""Day 24: count a transformer's weights, and the weights LoRA adds. Standard library only.

LoRA freezes a weight matrix W (d_in x d_out) and trains two thin matrices beside it: A (d_in x r) and
B (r x d_out). That is ``r * (d_in + d_out)`` new numbers per matrix, however large W is. Everything here is
arithmetic on shapes, so no model is downloaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
ALL_LINEAR = ATTENTION + MLP


def resolve_targets(targets: str | Iterable[str]) -> tuple[str, ...]:
    """Turn ``"attention"``, ``"all-linear"``, ``"q_proj,v_proj"`` or a list of names into a tuple of names."""
    if isinstance(targets, str):
        key = targets.strip().lower()
        if key == "attention":
            return ATTENTION
        if key in ("all-linear", "all_linear"):
            return ALL_LINEAR
        targets = key.split(",")
    names = tuple(dict.fromkeys(name.strip() for name in targets if name.strip()))
    if not names:
        raise ValueError("no target modules given")
    unknown = [name for name in names if name not in ALL_LINEAR]
    if unknown:
        raise ValueError(f"unknown target module(s): {', '.join(unknown)}; choose from {', '.join(ALL_LINEAR)}")
    return names


@dataclass(frozen=True)
class ModelSpec:
    """The shape of a decoder-only transformer, enough to count its weights."""

    hidden: int
    layers: int
    heads: int
    kv_heads: int
    intermediate: int
    vocab: int
    gated_mlp: bool = True  # gate, up and down matrices (Llama style); False means just up and down
    tied_embeddings: bool = False  # the output layer reuses the input embedding
    head_dim: int | None = None  # default: hidden // heads

    def __post_init__(self) -> None:
        for name in ("hidden", "layers", "heads", "kv_heads", "intermediate", "vocab"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.head_dim is not None and self.head_dim < 1:
            raise ValueError("head_dim must be at least 1")
        if self.heads % self.kv_heads:
            raise ValueError(f"heads ({self.heads}) must be a multiple of kv_heads ({self.kv_heads})")

    @classmethod
    def from_config(cls, config: dict, *, gated_mlp: bool = True) -> "ModelSpec":
        """Read a Hugging Face ``config.json`` that uses Llama-style field names. Mixture-of-experts is not supported."""
        if config.get("num_local_experts") or config.get("num_experts"):
            raise ValueError("mixture-of-experts models are not supported")
        try:
            heads = config["num_attention_heads"]
            return cls(hidden=config["hidden_size"], layers=config["num_hidden_layers"], heads=heads,
                       kv_heads=config.get("num_key_value_heads") or heads, intermediate=config["intermediate_size"],
                       vocab=config["vocab_size"], gated_mlp=gated_mlp,
                       tied_embeddings=bool(config.get("tie_word_embeddings", False)), head_dim=config.get("head_dim"))
        except KeyError as err:
            raise ValueError(f"config has no {err.args[0]!r} field") from None

    @property
    def dim(self) -> int:
        return self.head_dim or self.hidden // self.heads

    def linear_shapes(self) -> dict[str, tuple[int, int]]:
        """``name -> (d_in, d_out)`` for the matrices in one layer."""
        q_out, kv_out = self.heads * self.dim, self.kv_heads * self.dim
        shapes = {"q_proj": (self.hidden, q_out), "k_proj": (self.hidden, kv_out), "v_proj": (self.hidden, kv_out),
                  "o_proj": (q_out, self.hidden)}
        if self.gated_mlp:
            shapes["gate_proj"] = (self.hidden, self.intermediate)
        shapes["up_proj"] = (self.hidden, self.intermediate)
        shapes["down_proj"] = (self.intermediate, self.hidden)
        return shapes

    @property
    def linear_params(self) -> int:
        """Weights in the attention and MLP matrices: the ones that get quantized."""
        return self.layers * sum(d_in * d_out for d_in, d_out in self.linear_shapes().values())

    @property
    def total_params(self) -> int:
        embeddings = self.vocab * self.hidden * (1 if self.tied_embeddings else 2)
        norms = (2 * self.layers + 1) * self.hidden
        return self.linear_params + embeddings + norms

    def lora_params(self, rank: int, targets: str | Iterable[str] = ATTENTION) -> int:
        """Trainable weights when each target matrix in every layer gets a rank-``rank`` adapter."""
        if rank < 1:
            raise ValueError("rank must be at least 1")
        shapes = self.linear_shapes()
        names = resolve_targets(targets)
        missing = [name for name in names if name not in shapes]
        if missing:
            raise ValueError(f"this model has no {', '.join(missing)}")
        return self.layers * sum(rank * (shapes[name][0] + shapes[name][1]) for name in names)


# Llama-style shapes of about these sizes, so the totals match the published parameter counts.
# For your own model, read its config.json with ModelSpec.from_config.
PRESETS = {
    "1b": ModelSpec(hidden=2048, layers=16, heads=32, kv_heads=8, intermediate=8192, vocab=128256, tied_embeddings=True),
    "3b": ModelSpec(hidden=3072, layers=28, heads=24, kv_heads=8, intermediate=8192, vocab=128256, tied_embeddings=True),
    "7b": ModelSpec(hidden=4096, layers=32, heads=32, kv_heads=32, intermediate=11008, vocab=32000),
    "8b": ModelSpec(hidden=4096, layers=32, heads=32, kv_heads=8, intermediate=14336, vocab=128256),
    "13b": ModelSpec(hidden=5120, layers=40, heads=40, kv_heads=40, intermediate=13824, vocab=32000),
    "70b": ModelSpec(hidden=8192, layers=80, heads=64, kv_heads=8, intermediate=28672, vocab=128256),
}
