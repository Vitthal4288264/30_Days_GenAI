"""Day 26: the Weights & Biases side of a training run. Standard library only; ``wandb`` is imported when a run opens.

The Hugging Face Trainer logs to W&B by itself when ``report_to`` is ``wandb``. It reads its settings from environment
variables, and it joins a run that already exists. These hooks use both: ``wandb_env`` builds the variables,
``wandb_login_issue`` finds a missing key before any model is downloaded, and ``wandb_run`` opens the run first so the
whole QLoRA config is stored with it, not only the trainer arguments.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

from .check import Issue
from .config import QLoRAConfig

WANDB_MODES = ("online", "offline", "disabled")
LOG_MODELS = ("false", "checkpoint", "end")


def secret(name: str) -> str | None:
    """An environment variable, or a Colab secret of the same name (the key icon in Colab's left bar)."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        from google.colab import userdata

        return userdata.get(name) or None
    except Exception:  # not Colab, no access granted to this notebook, or no such secret: all mean "not found"
        return None


def saved_login() -> bool:
    """True when ``wandb login`` has saved a key in ``~/.netrc``."""
    netrc = Path.home() / ".netrc"
    return netrc.is_file() and "api.wandb.ai" in netrc.read_text(encoding="utf-8", errors="ignore")


def wandb_env(project: str, *, entity: str | None = None, mode: str = "online", log_model: str = "false") -> dict[str, str]:
    """The variables the Trainer's callback reads. ``WANDB_WATCH`` is off, because logging gradients is slow."""
    if not project.strip():
        raise ValueError("a W&B project name is needed")
    for name, value, allowed in (("mode", mode, WANDB_MODES), ("log_model", log_model, LOG_MODELS)):
        if value not in allowed:
            raise ValueError(f"W&B {name} {value!r} is not one of {', '.join(allowed)}")
    env = {"WANDB_PROJECT": project, "WANDB_MODE": mode, "WANDB_LOG_MODEL": log_model, "WANDB_WATCH": "false"}
    return {**env, "WANDB_ENTITY": entity} if entity else env


def wandb_login_issue(env: dict[str, str], has_key: bool) -> Issue | None:
    """Online mode with no key stops at a login prompt, which a script cannot answer."""
    if env["WANDB_MODE"] != "online" or has_key:
        return None
    return Issue("error", "wandb", "no WANDB_API_KEY (environment variable or Colab secret) and no saved login; "
                                   "set the key, or use --wandb-mode offline")


@contextlib.contextmanager
def wandb_run(config: QLoRAConfig, env: dict[str, str] | None, name: str | None):
    """Open the run with the QLoRA config attached and close it afterwards, marked failed if the block raised.
    ``env=None`` means no W&B: the block gets ``None``. Otherwise it gets the run, whose ``summary`` takes final numbers."""
    if env is None:
        yield None
        return
    os.environ.update(env)
    import wandb

    run = wandb.init(project=env["WANDB_PROJECT"], name=name, config=config.to_dict(), mode=env["WANDB_MODE"])
    try:
        yield run
    except BaseException:
        wandb.finish(exit_code=1)
        raise
    wandb.finish()
