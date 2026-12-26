"""Day 30: the capstone. The Day 29 agents behind a Gradio page, with a notification hook for the alerts.

Importing this package imports neither Gradio nor pydantic; ``build_app`` needs the first and the real scanner the second.
"""

from .app import build_app, handle_forget, handle_run
from .notify import (Hook, NotifyError, alert_text, console_hook, fan_out, file_hook, hooks_from_env, webhook_hook)
from .offline import FEED, catalogue, demo_session, stand_in_model
from .session import HEADERS, MODES, AgentSession, RunReport, SessionBusy

__all__ = [
    "AgentSession",
    "FEED",
    "HEADERS",
    "Hook",
    "MODES",
    "NotifyError",
    "RunReport",
    "SessionBusy",
    "alert_text",
    "build_app",
    "catalogue",
    "console_hook",
    "demo_session",
    "fan_out",
    "file_hook",
    "handle_forget",
    "handle_run",
    "hooks_from_env",
    "stand_in_model",
    "webhook_hook",
]
