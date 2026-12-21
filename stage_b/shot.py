"""Open the board in headless Chrome, let it run live for a while, report console errors and page state, save a screenshot.

A plain `chrome --screenshot` fires at page load, before the event stream and the chart data arrive,
so this drives Chrome over the DevTools protocol instead.

    python shot.py [--url http://localhost:8765/] [--wait 8] [--click-tf 15] [--out board.png]
"""
import argparse
import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.request

import websocket

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 9333

PROBE = """(() => { const t = id => document.getElementById(id)?.textContent.trim(); return JSON.stringify({
  theme: document.documentElement.dataset.theme,
  live: t('live'), meta: t('meta'), readout: t('readout'),
  chart: [t('ch-name'), t('ch-p')].join(' '),
  pulse: [t('p-name'), t('p-price'), t('p-ci'), t('p-ci-word')].join(' | '),
  mom: t('mom-read'), act: t('act-read'),
  signals: [...document.querySelectorAll('#signals .sg')].map(e => e.textContent.replace(/\\s+/g, ' ').trim()).slice(0, 3),
  cards: document.querySelectorAll('.card').length,
  feed_rows: document.querySelectorAll('#feed .tr').length,
  canvases: document.querySelectorAll('#chart canvas').length,
}); })()"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8765/")
    ap.add_argument("--wait", type=float, default=8)
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "board_cdp.png"))
    ap.add_argument("--js", help="extra expression to run after the wait (e.g. a click), then wait 2 s more")
    args = ap.parse_args()
    profile = tempfile.mkdtemp(prefix="pmwi-cdp-")
    chrome = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--remote-debugging-port={PORT}",
                               f"--user-data-dir={profile}", "--window-size=1600,1500", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list"))
                page = next(t for t in targets if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=30, suppress_origin=True)
        ids = iter(range(1, 10**6))
        logs = []

        def call(method, **params):
            i = next(ids)
            ws.send(json.dumps({"id": i, "method": method, "params": params}))
            while True:
                m = json.loads(ws.recv())
                if m.get("id") == i:
                    return m.get("result", {})
                collect(m)

        def collect(m):
            if m.get("method") == "Runtime.consoleAPICalled":
                p = m["params"]
                logs.append(f'console.{p["type"]}: ' + " ".join(str(a.get("value", a.get("description", ""))) for a in p["args"]))
            elif m.get("method") == "Runtime.exceptionThrown":
                d = m["params"]["exceptionDetails"]
                logs.append("EXCEPTION: " + (d.get("exception", {}).get("description") or d.get("text", "")))
            elif m.get("method") == "Log.entryAdded":
                e = m["params"]["entry"]
                logs.append(f'log.{e["level"]}: {e["text"]} {e.get("url", "")}')

        def pump(seconds):
            end = time.time() + seconds
            ws.settimeout(0.5)
            while time.time() < end:
                try:
                    collect(json.loads(ws.recv()))
                except websocket.WebSocketTimeoutException:
                    pass
            ws.settimeout(30)

        call("Runtime.enable")
        call("Log.enable")
        call("Page.enable")
        call("Page.navigate", url=args.url)
        pump(args.wait)
        print("state:", call("Runtime.evaluate", expression=PROBE)["result"].get("value"))
        if args.js:
            print("js:", call("Runtime.evaluate", expression=args.js)["result"].get("value"))
            pump(2)
            print("after js:", call("Runtime.evaluate", expression=PROBE)["result"].get("value"))
        shot = call("Page.captureScreenshot", format="png")
        with open(args.out, "wb") as f:
            f.write(base64.b64decode(shot["data"]))
        print("screenshot:", args.out)
        print("console:", *(logs or ["(clean)"]), sep="\n  ")
    finally:
        chrome.kill()


if __name__ == "__main__":
    main()
