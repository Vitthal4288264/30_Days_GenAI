"""Offline demo of the capstone without opening the page: the session the page's button calls, three alert hooks
(the console, a JSONL file, and a webhook received by a small server on this computer), a refusal, and a failing hook.
The products and the "model" are made up, so nothing is downloaded or paid for; the only network is localhost.

Run: python Day-30/demo.py     (then, for the page itself: PYTHONPATH=Day-30/src python -m genai30.capstone)
"""

import json
import sys
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.capstone import console_hook, demo_session, file_hook, webhook_hook  # noqa: E402

urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))  # localhost only: no proxy


def start_receiver():
    """A webhook receiver: keeps every JSON body it is sent."""
    got = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, got


def show(label, report):
    print(f"\n-- {label}\n{report.summary}")
    money = lambda value: f"{value:>9,.2f}" if value != "" else " " * 9  # noqa: E731
    for title, listed, worth, discount, _, result in report.rows:
        print(f"   {title:<30}{money(listed)}{money(worth)}{money(discount)}  {result}")
    if report.alerts:
        print("   alerts: " + " | ".join(report.alerts))


if __name__ == "__main__":
    folder = Path(tempfile.mkdtemp())
    server, received = start_receiver()
    hooks = {"console": console_hook(), "file": file_hook(folder / "alerts.jsonl"),
             "webhook": webhook_hook(f"http://127.0.0.1:{server.server_port}/hooks/PRIVATE-TOKEN")}
    session = demo_session(hooks, str(folder / "seen.json"))
    print(session.info())

    print("\n== three clicks on the button (fixed order, threshold $50) ==")
    for number in (1, 2, 3):
        show(f"click {number}", session.run("fixed", 50))
    print(f"\nthe webhook received {len(received)} message(s): {[m['title'] for m in received]}")
    print(f"the file holds {len((folder / 'alerts.jsonl').read_text().splitlines())} line(s); seen.json holds {json.loads((folder / 'seen.json').read_text())}")

    print("\n== a stand-in model that always asks for an alert; the planner's rules decide ==")
    session.forget()
    show("model mode, threshold $500: refused", session.run("model", 500))
    show("model mode, threshold $50: sent", session.run("model", 50))

    print("\n== the webhook goes down ==")
    server.shutdown()
    server.server_close()
    only_webhook = demo_session({"webhook": hooks["webhook"]})
    report = only_webhook.run()
    print(f"{report.summary[:110]}...\n   the deal is still unseen: {len(only_webhook.agent.seen) == 0}; it is tried again on the next run")
    both = demo_session({"console": console_hook(), "webhook": hooks["webhook"]})
    show("console + dead webhook: the alert still gets out", both.run())
