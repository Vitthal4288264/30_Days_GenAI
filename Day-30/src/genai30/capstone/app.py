"""Day 30, part 4: the Gradio page. Gradio is imported inside ``build_app`` only; ``handle_run`` is plain Python.

One button runs the agents. The page shows what happened, a table of the priced deals, the alerts and this run's log.
"""

from __future__ import annotations

from typing import Any

from .session import HEADERS, MODES, AgentSession, SessionBusy

Shown = tuple[str, list[list], str, str]  # summary, table rows, alerts, log


def handle_run(session: AgentSession, mode: str, threshold: float | None) -> Shown:
    """What the Run button shows. A refused request (busy, bad value) becomes text on the page, not an exception."""
    try:
        report = session.run(mode, threshold)
    except (ValueError, SessionBusy) as err:
        return f"[error] {err}", [], "", ""
    return report.summary, report.rows, "\n".join(report.alerts) or "no alert this run", report.log


def handle_forget(session: AgentSession) -> str:
    try:
        count = session.forget()
    except (OSError, SessionBusy) as err:
        return f"[error] {err}"
    return f"Forgot {count} alerted deal(s); they can be alerted again."


def build_app(session: AgentSession, title: str = "Day 30: deal-hunting agents") -> Any:
    """Build (but do not launch) the page. The model choice is offered only when the session has a chat client."""
    try:
        import gradio as gr  # imported here so the rest of the package works without Gradio
    except ImportError as err:
        raise ImportError("the web page needs Gradio: pip install -e .[ui]") from err
    with gr.Blocks(title=title) as app:
        gr.Markdown(f"# {title}\n{session.info()}")
        with gr.Row():
            mode = gr.Radio(list(MODES) if session.client else ["fixed"], value="fixed", label="Who decides the order of the steps?",
                            info="fixed: the planner runs scan, price, alert. model: a chat model calls the same steps as tools.")
            threshold = gr.Slider(0, max(500, 2 * session.agent.threshold), value=session.agent.threshold, step=5,
                                  label="Alert only if the discount is more than ($)")
        with gr.Row():
            run = gr.Button("Run the agents", variant="primary")
            forget = gr.Button("Forget past alerts")
        summary = gr.Textbox(label="What happened", interactive=False)
        table = gr.Dataframe(headers=HEADERS, value=[], interactive=False, wrap=True, label="Deals priced in this run")
        alerts = gr.Textbox(label="Alerts", lines=3, interactive=False)
        log = gr.Textbox(label="Agent log, this run", lines=12, interactive=False)
        run.click(lambda m, t: handle_run(session, m, t), [mode, threshold], [summary, table, alerts, log], api_name="run")
        forget.click(lambda: handle_forget(session), None, summary, api_name="forget")
    return app
