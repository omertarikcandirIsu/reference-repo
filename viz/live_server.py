"""Serve a live DSDE dashboard and append its callback stream to JSONL.

Run with ``python -m viz.live_server --instance Ca1-2,3,15.csv --max-fe 400``.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import errno
import json
from pathlib import Path
import queue
import threading
import webbrowser
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.dsde import run_dsde
from problem import load_instance

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_INSTANCE = ROOT / "PlatEMO-2EVRPLDTW" / "Instance" / "Ca1-2,3,15.csv"


class EventBroker:
    """In-memory replay plus fan-out for Server-Sent Events clients."""
    def __init__(self):
        self.events = []
        self.subscribers = []
        self.done = False
        self.lock = threading.Lock()

    def publish(self, event):
        with self.lock:
            self.events.append(event)
            for subscriber in self.subscribers:
                subscriber.put(event)

    def subscribe(self, after_seq=0):
        subscriber = queue.Queue()
        with self.lock:
            for event in self.events:
                if int(event.get("seq", 0)) > after_seq: subscriber.put(event)
            if self.done: subscriber.put(None)
            else: self.subscribers.append(subscriber)
        return subscriber

    def finish(self):
        with self.lock:
            self.done = True
            for subscriber in self.subscribers: subscriber.put(None)
            self.subscribers.clear()


def _append_jsonl(path, event, lock):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock, path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()


def run_live_job(instance, max_fe=400, seed=19, population_size=24,
                 variant="DSDE + EGECS + ES", event_path=ROOT / "outputs" / "live_events.jsonl",
                 on_event=None):
    """Execute one run, persist every algorithm event, and optionally forward it."""
    variants = {
        "DSDE": (False, False),
        "DSDE + EGECS": (True, False),
        "DSDE + EGECS + ES": (True, True),
    }
    if variant not in variants: raise ValueError(f"Unknown variant: {variant}")
    if max_fe < population_size: raise ValueError("max_fe must cover initial population")
    use_egecs, use_es = variants[variant]
    generations = max(1, int(math.ceil(max_fe / population_size)) - 1)
    event_lock = threading.Lock()
    event_file = Path(event_path)
    event_file.parent.mkdir(parents=True, exist_ok=True)
    event_file.write_text("", encoding="utf-8")
    sequence = 0
    last_event = {}

    def emit(event):
        nonlocal sequence, last_event
        sequence += 1
        event["seq"] = sequence
        event["variant"] = variant
        event["seed"] = int(seed)
        event["use_egecs"] = use_egecs
        event["use_es"] = use_es
        _append_jsonl(event_file, event, event_lock)
        last_event = dict(event)
        if on_event is not None: on_event(event)

    result = run_dsde(instance, population_size=population_size,
                      generations=generations, seed=seed, max_fe=max_fe,
                      use_egecs=use_egecs, use_es=use_es, on_event=emit)
    final_event = dict(last_event)
    final_event.update(event="complete", generation=result["generations"],
                       fe_used=result["FE"], max_fe=int(max_fe), hv=float(result["hv"]),
                       cv_zero_count=sum(p["CV"] == 0.0 for p in result["feasible"]))
    emit(final_event)
    return result


def make_handler(broker, status, event_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args): pass

        def do_GET(self):
            endpoint, _, query = self.path.partition("?")
            if endpoint in ("/", "/index.html"):
                body = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            elif endpoint == "/status":
                with status["lock"]:
                    body = json.dumps({k: v for k, v in status.items() if k != "lock"}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            elif endpoint == "/history":
                events = []
                path = Path(event_path)
                if path.exists():
                    for line in path.read_text(encoding="utf-8").splitlines():
                        try: events.append(json.loads(line))
                        except json.JSONDecodeError: continue
                body = json.dumps({"events": events}, ensure_ascii=False).encode("utf-8")
                self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            elif endpoint == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                params = dict(part.split("=", 1) for part in query.split("&") if "=" in part)
                try: after_seq = int(params.get("after_seq", 0))
                except ValueError: after_seq = 0
                subscriber = broker.subscribe(after_seq)
                try:
                    while True:
                        try: event = subscriber.get(timeout=15)
                        except queue.Empty:
                            self.wfile.write(b": keep-alive\n\n"); self.wfile.flush(); continue
                        if event is None:
                            self.close_connection = True
                            break
                        data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
                        self.wfile.write(f"data: {data}\n\n".encode("utf-8")); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError): pass
            else:
                self.send_error(404)
    return Handler


def _raise_for_server_error(exc, port):
    """Explain an occupied port without hiding unrelated bind failures."""
    if exc.errno == errno.EADDRINUSE:
        raise RuntimeError(
            f"Live dashboard port {port} is already in use; choose another --port or use --port 0"
        ) from exc
    if exc.errno in (errno.EACCES, errno.EPERM):
        raise RuntimeError(
            "The operating system denied opening the dashboard's local network socket. "
            "Run this command in a terminal that permits localhost servers; if the port "
            "is restricted, use --host 127.0.0.1 --port 8766."
        ) from exc
    raise exc


def serve(instance, max_fe=400, seed=19, population_size=24,
          variant="DSDE + EGECS + ES", host="127.0.0.1", port=8765,
          event_path=ROOT / "outputs" / "live_events.jsonl", open_browser=True):
    """Start the HTTP dashboard and run DSDE in a background thread."""
    broker = EventBroker()
    status = {"state": "running", "instance": instance.name, "variant": variant,
              "fe_used": 0, "max_fe": int(max_fe), "hv": None, "error": None,
              "lock": threading.Lock()}

    def on_event(event):
        latest_event.update(event)
        if event.get("event") in ("generation", "complete", "early_stopping"):
            with status["lock"]:
                status.update(fe_used=event.get("fe_used", 0), hv=event.get("hv"),
                              state="complete" if event["event"] == "complete" else status["state"])
        broker.publish(event)

    latest_event = {}

    def job():
        try:
            run_live_job(instance, max_fe, seed, population_size, variant, event_path, on_event)
        except Exception as exc:
            event = dict(latest_event)
            event.update(event="error", seq=int(event.get("seq", 0)) + 1,
                         message=str(exc))
            with status["lock"]: status.update(state="error", error=str(exc))
            _append_jsonl(event_path, event, threading.Lock())
            broker.publish(event)
        finally:
            broker.finish()

    try:
        server = ThreadingHTTPServer((host, port), make_handler(broker, status, event_path))
    except OSError as exc:
        _raise_for_server_error(exc, port)
    event_file = Path(event_path)
    event_file.parent.mkdir(parents=True, exist_ok=True)
    # Clear previous-run JSONL before serving /history, so a fast page load
    # cannot briefly render stale routes or objectives.
    event_file.write_text("", encoding="utf-8")
    thread = threading.Thread(target=job, name="dsde-live-run", daemon=True)
    thread.start()
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"Live DSDE dashboard: {url}", flush=True)
    print(f"JSONL event log: {Path(event_path).resolve()}", flush=True)
    if open_browser:
        try: webbrowser.open(url, new=2)
        except Exception: pass
    try: server.serve_forever()
    except KeyboardInterrupt: print("\nStopping live dashboard…")
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)
    return server


def _resolve_instance(value):
    path = Path(value)
    if path.is_file(): return load_instance(path)
    if path.suffix.lower() != ".csv": path = path.with_suffix(".csv")
    path = ROOT / "PlatEMO-2EVRPLDTW" / "Instance" / path.name
    if not path.is_file(): raise FileNotFoundError(f"Instance CSV not found: {value}")
    return load_instance(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", default=str(DEFAULT_INSTANCE))
    parser.add_argument("--max-fe", type=int, default=400)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--population-size", type=int, default=24)
    parser.add_argument("--variant", choices=[v[0] for v in (
        ("DSDE",), ("DSDE + EGECS",), ("DSDE + EGECS + ES",))],
        default="DSDE + EGECS + ES")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--event-path", type=Path, default=ROOT / "outputs" / "live_events.jsonl")
    args = parser.parse_args(argv)
    serve(_resolve_instance(args.instance), args.max_fe, args.seed, args.population_size,
          args.variant, args.host, args.port, args.event_path, not args.no_browser)


if __name__ == "__main__":
    main()
