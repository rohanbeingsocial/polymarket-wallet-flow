"""Offline test: a fake Data API + Gamma server exercises triage, the deep-download queue,
full-history download with stop/resume, maker tagging and the stats.

Polymarket is unreachable from the dev machine, so this is how the pipeline gets
exercised locally. Run: python test_offline.py
"""
import json
import os
import tempfile
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# 0xeee is the market maker: 90% maker fills, both sides of every market, near-zero margin.
WALLETS = ["0xaaa", "0xbbb", "0xccc", "0xddd", "0xeee"]
# 0xddd gets 30 pages so it is still mid-walk when the test stops the run.
FILLS_PER_WALLET = {"0xaaa": 2350, "0xbbb": 40, "0xccc": 0, "0xddd": 3000, "0xeee": 1200}
PAGE = 100  # small pages so every walk spans many cursors
FLAKY = {"seen": 0}  # /flaky429 answers 429 once, then 200
STALE_CURSORS = set()  # cursors the server rejects once with 400, to test restart-from-scratch


def fake_fills(wallet):
    n = FILLS_PER_WALLET[wallet]
    rows = [{"timestamp": 1_700_000_000 + i * 60, "condition_id": f"c{i % 45}", "token_id": f"c{i % 45}-{i % 2}",
             "title": f"Market {i % 45}", "outcome": ["Yes", "No"][i % 2], "outcome_index": i % 2,
             "side": "BUY" if i % 5 else "SELL", "size": 10.0 + i, "price": 0.3, "transaction_hash": f"0x{i:06x}",
             "bio": "dropped", "profile_image": "dropped"} for i in range(n)]
    return rows[::-1]  # the real feed is newest first


def is_taker(wallet, fill):
    return int(fill["transaction_hash"], 16) % (10 if wallet == "0xeee" else 3) == 0


def fake_positions(wallet, status):
    if wallet == "0xccc":
        return []
    sides = (0, 1) if wallet == "0xeee" else (0,)
    if status == "CLOSED":
        return [{"condition_id": f"c{i}", "token_id": f"c{i}-{k}", "title": f"Market {i}", "outcome": "Yes",
                 "outcome_index": k, "status": "CLOSED", "avg_price": 0.4, "total_size": 100, "realized_pnl": 5,
                 "last_event_at": i} for i in range(45) for k in sides]
    if status == "CLOSED_GLITCH":  # never queried; see the direct check in main()
        return []
    if status == "REDEEMABLE_LOST":  # unknown to Gamma -> fallback says lost
        return [{"condition_id": f"x{i}", "token_id": f"x{i}-0", "outcome_index": 0, "status": "REDEEMABLE",
                 "avg_price": 0.3, "total_size": 50} for i in range(5)]
    if status == "OPEN":  # unknown to Gamma, redeemable -> fallback says won
        return [{"condition_id": f"y{i}", "token_id": f"y{i}-0", "outcome_index": 0, "status": "REDEEMABLE",
                 "avg_price": 0.5, "total_size": 20} for i in range(3)]
    return []


def gamma_market(cid, closed):
    """c0..c39 resolved YES (even ids tagged politics), c40..c44 still open; x*/y* unknown."""
    if not cid.startswith("c"):
        return None
    i = int(cid[1:])
    is_closed = i < 40
    if is_closed != closed:
        return None
    return {"conditionId": cid, "question": f"Market {i}?", "closed": is_closed,
            "outcomePrices": json.dumps(["1", "0"] if is_closed else ["0.6", "0.4"]),
            "umaResolutionStatus": "resolved" if is_closed else None, "closedTime": "2026-01-01 00:00:00+00",
            "tags": [{"slug": "politics", "label": "Politics"}] if i % 2 == 0 else [{"slug": "sports"}]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def page(self, rows, q):
        cursor = q.get("cursor")
        if cursor in STALE_CURSORS:  # one-shot: offsets repeat here, real signed cursors would not
            STALE_CURSORS.discard(cursor)
            return self.send(400, {"error": "cursor expired"})
        size = min(int(q.get("limit") or PAGE), PAGE)
        start = int(cursor or 0)
        nxt = str(start + size) if start + size < len(rows) else None
        self.send(200, {"data": rows[start:start + size], "pagination": {"next_cursor": nxt}})

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        multi = urllib.parse.parse_qs(url.query)
        q = {k: v[0] for k, v in multi.items()}
        if url.path == "/v2/leaderboard":
            rows = [{"rank": i + 1, "user_id": w, "user_name": f"user{i}", "pnl": 100 - i, "volume": 1}
                    for i, w in enumerate(WALLETS)]
            return self.send(200, {"data": rows, "pagination": {"next_cursor": None}})
        if url.path == "/v2/user-volume":
            n = FILLS_PER_WALLET[q["user"]]
            return self.send(200, {"data": {"trade_count": n, "volume": n * 10, "volume_usdc": 100_000}})
        if url.path == "/v2/user-stats":
            pnl = 10 if q["user"] == "0xeee" else 10_000
            point = {"realized_pnl": pnl, "maker_rebate": 3.5, "reward_income": None, "trade_count": 7}  # real shape
            return self.send(200, {"data": {"trades": 45, "all_time_pnl": point, "biggest_win": 50, "join_date": 1}})
        if url.path == "/v2/positions":
            return self.page(fake_positions(q["user"], q["status"]), q)
        if url.path == "/v2/trades":
            rows = fake_fills(q["user"])
            if q["taker_only"] == "true":
                rows = [f for f in rows if is_taker(q["user"], f)]
            lo, hi = int(q.get("start") or 0), int(q.get("end") or 0)
            rows = [f for f in rows if (lo <= 1 or f["timestamp"] >= lo) and (not hi or f["timestamp"] <= hi)]
            return self.page(rows, q)
        if url.path == "/flaky429":
            FLAKY["seen"] += 1
            if FLAKY["seen"] == 1:
                return self.send(429, {"error": "rate limited"})
            return self.send(200, {"ok": True})
        if url.path == "/markets":
            closed = q["closed"] == "true"
            found = [gamma_market(c, closed) for c in multi["condition_ids"]]
            return self.send(200, [m for m in found if m])
        self.send(404, {"error": "unknown path"})


class FakeWorksheet:
    def __init__(self):
        self.rows, self.row_count = [], 1000

    def clear(self):
        self.rows = []

    def resize(self, rows, cols):
        self.row_count = rows

    def freeze(self, rows):
        if rows >= self.row_count:  # same rule the real Sheets API enforces
            raise RuntimeError("You can't freeze all visible rows on the sheet.")

    def update(self, values, range_name):
        self.rows = [list(r) for r in values]

    def append_rows(self, rows, value_input_option):
        self.rows.extend(rows)


def fake_sheet(columns):
    """A LiveSheet wired to in-memory worksheets (skips the Google calls in __init__)."""
    from live_sheet import LiveSheet
    sheet = LiveSheet.__new__(LiveSheet)
    sheet.columns, sheet.buffer, sheet.last_flush, sheet.min_interval_s = tuple(columns), [], 0.0, 0
    sheet.rows_tab, sheet.progress = FakeWorksheet(), FakeWorksheet()
    return sheet


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["PM_DATA_API"] = os.environ["PM_GAMMA_API"] = f"http://127.0.0.1:{server.server_port}"
    os.environ["PM_DATA_DIR"] = tempfile.mkdtemp()
    import sys
    import compute_stats
    import fetch_leaderboard
    import fetch_wallets
    import pm
    import triage
    data = pm.DATA_DIR
    triage.MM_MIN_SAMPLE_FILLS = 50  # the fake server serves at most 100 fills per page

    sys.argv = ["fetch_leaderboard.py", "--category", "politics", "--top", "10"]
    fetch_leaderboard.main()
    board = data / "leaderboard_politics_all.json"

    # --- Triage: cheap pass, market-maker flag, Gamma outcomes + fallbacks, politics split.
    tsheet = fake_sheet(triage.COLUMNS)
    triage.run(board, workers=3, sheet=tsheet, tick_s=0.2)
    t = {w: pm.read_json(data / "triage" / f"{w}.json")["stats"] for w in WALLETS}
    assert t["0xeee"]["likely_market_maker"] and not t["0xaaa"]["likely_market_maker"], (t["0xeee"], t["0xaaa"])
    assert abs(t["0xeee"]["maker_share_sample"] - 0.9) < 0.02, t["0xeee"]["maker_share_sample"]
    a = t["0xaaa"]
    # 40 Gamma-resolved wins (edge .6) + 5 fallback losses (edge -.3) + 3 fallback wins (edge .5)
    assert a["resolved_markets"] == 48 and abs(a["edge_per_bet"] - 0.5) < 1e-9, a
    assert a["politics_resolved_markets"] == 20 and abs(a["politics_edge_per_bet"] - 0.6) < 1e-9, a
    assert a["lifetime_fills"] == 2350 and len(tsheet.rows_tab.rows) == 1 + len(WALLETS)
    assert a["all_time_pnl"] == 10_000 and a["maker_rebate_usdc"] == 3.5 and a["reward_income_usdc"] is None, a
    bot = {"resolved_markets": 70_000, "pnl_margin": 0.013, "politics_share": 0.4}  # cry.eth2 shape
    assert not triage.worth_full_history(bot), "breadth-without-margin bot should be skipped"
    assert triage.worth_full_history({**bot, "pnl_margin": 0.5}), "a real margin keeps a broad trader"
    assert not triage.worth_full_history({"politics_share": 0.1, "politics_resolved_markets": 2}), "off-domain"
    assert triage.worth_full_history({"politics_share": 0.1, "politics_resolved_markets": 50}), "domain by count"
    glitch = [{"condition_id": "c0", "outcome_index": 0, "total_size": 1932162.4, "avg_price": 193471.678,
               "_from": "CLOSED"}]  # a real row the API served once; must not become a bet
    assert compute_stats.resolved_bets(glitch, {"c0": {"payouts": [1, 0]}}) == []
    queue = triage.deep_queue(board)
    # smallest first; 0xeee is the market maker and 0xccc has no history at all, so both are skipped
    assert queue == ["0xbbb", "0xaaa", "0xddd"], queue  # 40, 2350, 3000 fills
    print("triage OK:", {w: t[w]["likely_market_maker"] for w in WALLETS})

    # --- Deep download run 1: stop once both big wallets are mid-way through their fills.
    fill_pages = {"0xaaa": 0, "0xddd": 0}
    original_page = fetch_wallets.Progress.page

    def page_then_maybe_stop(self, wallet, walk, walk_rows, new_rows):
        original_page(self, wallet, walk, walk_rows, new_rows)
        if wallet in fill_pages and walk == "fills":
            fill_pages[wallet] += 1
            if fill_pages["0xaaa"] >= 7 and fill_pages["0xddd"] >= 3:
                fetch_wallets.STOP.set()
    fetch_wallets.Progress.page = page_then_maybe_stop
    fetch_wallets.run(board, wallets=queue, workers=4, sheet=fake_sheet(compute_stats.COLUMNS), tick_s=0.2)
    fetch_wallets.Progress.page = original_page
    states = {w: json.loads((data / "wallets" / w / "state.json").read_text()) for w in fill_pages}
    for w, state in states.items():
        assert not state["walks"]["fills"]["done"] and state["walks"]["fills"]["cursor"], f"{w} should be mid-walk"
        print(f"run 1 stopped {w} mid-walk at {state['walks']['fills']['rows']} fill rows")

    # 0xaaa: a page written after the last saved state (corrupt tail) -> must resume at the exact page.
    with open(data / "wallets" / "0xaaa" / "fills.jsonl.gz", "ab") as fh:
        fh.write(b"half-written page")
    # 0xddd: saved cursor expired -> must restart that walk from scratch.
    STALE_CURSORS.add(states["0xddd"]["walks"]["fills"]["cursor"])

    requests = []
    original_get = pm.get
    pm.get = lambda path, params=None, base=None: requests.append((path, dict(params or {}))) or original_get(
        path, params, base)
    sheet = fake_sheet(compute_stats.COLUMNS)
    fetch_wallets.run(board, wallets=queue, workers=4, sheet=sheet, tick_s=0.2)
    pm.get = original_get
    aaa = [p for path, p in requests if p.get("user") == "0xaaa" and p.get("taker_only") == "false"]
    assert aaa[0].get("cursor") == states["0xaaa"]["walks"]["fills"]["cursor"], "0xaaa did not resume"
    ddd = [p for path, p in requests if p.get("user") == "0xddd" and p.get("taker_only") == "false"]
    assert ddd[1].get("cursor") is None, "0xddd should restart after the expired cursor"
    assert not (data / "wallets" / "0xeee").exists(), "market maker should not be deep-downloaded"

    for wallet in queue:
        fills = list(compute_stats.iter_fills(data / "wallets" / wallet))
        expected = fake_fills(wallet)
        assert len(fills) == len(expected), (wallet, len(fills), len(expected))
        assert {f["transaction_hash"] for f in fills} == {f["transaction_hash"] for f in expected}, wallet
        wrong = [f for f in fills if f["maker"] == is_taker(wallet, f)]
        assert not wrong, (wallet, len(wrong), "mis-tagged maker flags")
        assert "bio" not in (fills[0] if fills else {}), "profile fields should be dropped"

    stats = pm.read_json(data / "stats" / "0xaaa.json")["stats"]
    expected_maker = sum(not is_taker("0xaaa", f) for f in fake_fills("0xaaa")) / FILLS_PER_WALLET["0xaaa"]
    assert abs(stats["maker_fill_share"] - expected_maker) < 1e-9, stats["maker_fill_share"]
    assert stats["resolved_markets"] == 48 and abs(stats["edge_per_bet"] - 0.5) < 1e-9, stats
    assert stats["median_hold_hours"], "hold time should use Gamma closedTime"
    csv_lines = (data / "stats_summary.csv").read_text().strip().splitlines()
    assert len(csv_lines) == 1 + len(queue) and len(sheet.rows_tab.rows) == 1 + len(queue), csv_lines
    assert sheet.progress.rows[1] == ["wallets done", f"{len(queue)}/{len(queue)}", ""]
    assert len(pm.read_json(data / "markets.json.gz")) == 40  # only closed markets persisted
    print(f"deep OK: maker share {stats['maker_fill_share']:.3f}, edge {stats['edge_per_bet']:.2f}, "
          f"csv rows {len(csv_lines) - 1}, sheet rows {len(sheet.rows_tab.rows) - 1}")
    # --- Gamma throttle: requests are spaced out and never exceed the concurrency gate.
    import time
    from concurrent.futures import ThreadPoolExecutor as Pool
    import markets
    calls = 12
    started = time.monotonic()
    with Pool(max_workers=6) as pool:
        list(pool.map(lambda _: markets.gamma_get("/markets", {"condition_ids": ["c1"], "closed": "true"}),
                      range(calls)))
    spacing = time.monotonic() - started
    expected = (calls - 1) * markets.GAMMA_MIN_GAP_S
    assert spacing >= expected * 0.9, (spacing, expected)  # 10% slack: Windows timers tick ~16ms
    print(f"gamma throttle OK: {calls} calls took {spacing:.1f}s")

    # --- A 429 is retried rather than failing the wallet (backoff skipped here).
    real_sleep = pm.time.sleep
    pm.time.sleep = lambda seconds: None
    assert pm.get("/flaky429")["ok"] and FLAKY["seen"] == 2
    pm.time.sleep = real_sleep
    print("429 retry OK")

    print("ALL OFFLINE CHECKS PASSED")
    server.shutdown()


if __name__ == "__main__":
    main()
