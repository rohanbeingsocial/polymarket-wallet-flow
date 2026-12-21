"""Serve the sentiment board from inside live.py's process, and push every change to the browser.

live.py owns the data; this module only hands it out:
  /              index.html (and /vendor/*: candlekit + lightweight-charts, no build step)
  /state.json    the latest board state (flows per bucket, ticker)
  /prints?market=ID   every taker print on one market as [ts_ms, p_yes_cents, usd, direction, bucket]
  /events        Server-Sent Events: `state` when the board changes, `tick` after every poll,
                 `prints` with the new prints of that poll. The page never has to ask twice.

Each published item gets a version number. /prints returns the version it reflects, so the page
applies only pushed prints newer than what it already loaded, with no gap and no double count.
"""
import functools
import json
import threading
from collections import defaultdict, deque
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

KEEPALIVE_S = 15


class Hub:
    def __init__(self):
        self.cond = threading.Condition()
        self.version = 0
        self.state = "null"
        self.log = deque(maxlen=500)  # (version, event, payload) for SSE clients catching up
        self.prints = defaultdict(list)  # market id -> every print so far

    def publish(self, state=None, fresh=None, tick=None):
        with self.cond:
            if fresh:
                self.version += 1
                for mid, rows in fresh.items():
                    self.prints[mid].extend(rows)
                self.log.append((self.version, "prints", json.dumps({"v": self.version, "m": fresh})))
            if state is not None:
                self.version += 1
                self.state = json.dumps(state)
                self.log.append((self.version, "state", self.state))
            if tick is not None:
                self.version += 1
                self.log.append((self.version, "tick", json.dumps(tick)))
            self.cond.notify_all()

    def since(self, last, timeout):
        """Items newer than `last`, waiting up to `timeout`. None means the client fell behind the log."""
        with self.cond:
            self.cond.wait_for(lambda: self.version > last, timeout=timeout)
            if self.log and self.log[0][0] > last + 1:
                return None, self.version
            return [x for x in self.log if x[0] > last], self.version


class Handler(SimpleHTTPRequestHandler):
    # Windows' registry often maps .js to text/plain, and browsers refuse ES modules served that way.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".html": "text/html"}

    def __init__(self, *args, hub=None, **kw):
        self.hub = hub
        super().__init__(*args, **kw)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/events":
            return self.events()
        if url.path == "/state.json":
            with self.hub.cond:
                return self.send_json(self.hub.state)
        if url.path == "/prints":
            mid = int((parse_qs(url.query).get("market") or ["0"])[0])
            with self.hub.cond:
                body = json.dumps({"v": self.hub.version, "rows": self.hub.prints.get(mid, [])})
            return self.send_json(body)
        return super().do_GET()

    def send_json(self, body):
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        with self.hub.cond:
            last, state = self.hub.version, self.hub.state
        try:
            self.wfile.write(f"event: state\ndata: {state}\n\n".encode())
            while True:
                items, last = self.hub.since(last, KEEPALIVE_S)
                if items is None:  # too far behind to replay: the page reloads its prints
                    self.wfile.write(b"event: reload\ndata: {}\n\n")
                    continue
                if not items:
                    self.wfile.write(b": keepalive\n\n")
                for _, event, payload in items:
                    self.wfile.write(f"event: {event}\ndata: {payload}\n\n".encode())
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return


def serve(hub, port):
    handler = functools.partial(Handler, hub=hub, directory=str(Path(__file__).parent))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"board on http://localhost:{port}", flush=True)
    return server
