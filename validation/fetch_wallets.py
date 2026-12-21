"""Download every leaderboard wallet's FULL raw history, resumable page by page.

Per wallet, in <data>/wallets/<address>/:
  positions_{CLOSED,OPEN,REDEEMABLE_LOST}.jsonl.gz  every position ever held (archived markets included)
  taker.jsonl.gz   hashes of fills where the wallet took liquidity (taker_only=true walk)
  fills.jsonl.gz   every fill since the wallet's first trade, each tagged "maker": true/false
  state.json       cursor + byte offset per walk, so a disconnect resumes at the exact page

A fill is a maker fill when it appears in the full feed but not in the taker-only feed.
The taker walk runs first so fills can be tagged as they stream in. Both walks share a
fixed `end` timestamp so trades arriving mid-download cannot be mis-tagged.

When a wallet finishes, its markets are looked up (markets.py), stats are computed
(compute_stats.py), and a row goes to <data>/stats_summary.csv and the live sheet.

CLI: python fetch_wallets.py --board <data>/leaderboard_politics_all.json
Colab: fetch_wallets.run(board_path, wallets=triage.deep_queue(board_path), sheet=live_sheet.LiveSheet(...)).
"""
import argparse
import hashlib
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import compute_stats
import pm
from markets import MarketCache

POSITION_FIELDS = ("condition_id", "token_id", "title", "slug", "event_slug", "outcome", "outcome_index", "status",
                   "avg_price", "total_size", "current_size", "entry_cost_usdc", "realized_pnl", "unrealized_pnl",
                   "current_price", "last_event_at", "end_date", "negative_risk")
FILL_FIELDS = ("timestamp", "condition_id", "token_id", "title", "slug", "event_slug", "outcome", "outcome_index",
               "side", "size", "price", "transaction_hash")
STOP = threading.Event()  # set on Ctrl-C / Colab "stop" so workers exit between pages


class Stopped(Exception):
    pass


class Progress:
    """Counters the main thread reads for the live sheet; workers update them."""

    def __init__(self, total, done):
        self.total, self.done, self.failed = total, done, 0
        self.rows, self.started = 0, time.time()
        self.in_flight = {}
        self.lock = threading.Lock()

    def page(self, wallet, walk, walk_rows, new_rows):
        with self.lock:
            self.rows += new_rows
            self.in_flight[wallet] = (walk, walk_rows)

    def finish(self, wallet, ok):
        with self.lock:
            self.in_flight.pop(wallet, None)
            self.done += ok
            self.failed += not ok

    def snapshot(self):
        with self.lock:
            elapsed = time.time() - self.started
            lines = [["updated (UTC)", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())],
                     ["wallets done", f"{self.done}/{self.total}"], ["wallets failed", self.failed],
                     ["rows downloaded this run", self.rows], ["rows/sec", round(self.rows / max(elapsed, 1))],
                     ["elapsed min", round(elapsed / 60, 1)], [], ["in flight: wallet", "walk", "rows so far"]]
            return lines + [[w, walk, n] for w, (walk, n) in sorted(self.in_flight.items())]


def fill_hash(row):
    key = f'{row.get("transaction_hash")}|{row.get("token_id")}|{row.get("side")}|{row.get("size")}|{row.get("price")}'
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")


def slim(fields):
    return lambda rows: [{k: r.get(k) for k in fields} for r in rows]


def make_fill_tagger(wallet_dir):
    """Tag fills maker/taker against the taker-walk hashes (multiset match).

    Re-reads fills already on disk so a resumed walk continues with the right counts.
    """
    taker = Counter(pm.read_jsonl_gz(wallet_dir / "taker.jsonl.gz"))
    for f in pm.read_jsonl_gz(wallet_dir / "fills.jsonl.gz"):
        if not f["maker"]:
            taker[fill_hash(f)] -= 1

    def tag(rows):
        out = []
        for r in rows:
            fill = {k: r.get(k) for k in FILL_FIELDS}
            h = fill_hash(fill)
            fill["maker"] = taker[h] <= 0
            if taker[h] > 0:
                taker[h] -= 1
            out.append(fill)
        return out
    return tag


def walks(wallet, end_ts):
    """(name, path, params, transform factory) in run order; taker must precede fills."""
    trades = {"user": wallet, "start": 1, "end": end_ts, "limit": 1000}  # start=1 means full history
    return [
        ("positions_CLOSED", "/v2/positions", {"user": wallet, "status": "CLOSED", "limit": 1000},
         lambda d: slim(POSITION_FIELDS)),
        ("positions_OPEN", "/v2/positions", {"user": wallet, "status": "OPEN", "include_archived": "true",
                                             "limit": 1000}, lambda d: slim(POSITION_FIELDS)),
        ("positions_REDEEMABLE_LOST", "/v2/positions", {"user": wallet, "status": "REDEEMABLE_LOST",
                                                        "include_archived": "true", "limit": 1000},
         lambda d: slim(POSITION_FIELDS)),
        ("taker", "/v2/trades", {**trades, "taker_only": "true"}, lambda d: lambda rows: [fill_hash(r) for r in rows]),
        ("fills", "/v2/trades", {**trades, "taker_only": "false"}, make_fill_tagger),
    ]


def save_state(wallet_dir, state):
    tmp = wallet_dir / "state.json.tmp"
    tmp.write_text(json.dumps(state))
    os.replace(tmp, wallet_dir / "state.json")


def run_walk(wallet_dir, state, name, path, params, make_transform, max_rows, on_page):
    walk = state["walks"].setdefault(name, {"cursor": None, "bytes": 0, "rows": 0, "done": False})
    if walk["done"]:
        return
    out = wallet_dir / f"{name}.jsonl.gz"
    for attempt in (1, 2):
        size = out.stat().st_size if out.exists() else 0
        if size < walk["bytes"]:  # saved state ran ahead of the data (unsynced Drive write): start over
            walk.update(cursor=None, bytes=0, rows=0)
        if out.exists():
            os.truncate(out, walk["bytes"])  # drop a page written after the last saved state
        transform = make_transform(wallet_dir)
        try:
            for rows, cursor in pm.pages(path, params, walk["cursor"]):
                if STOP.is_set():
                    raise Stopped()
                if rows:
                    pm.append_jsonl_gz(out, transform(rows))
                walk.update(cursor=cursor, bytes=out.stat().st_size if out.exists() else 0,
                            rows=walk["rows"] + len(rows))
                save_state(wallet_dir, state)
                on_page(name, walk["rows"], len(rows))
                if max_rows and cursor and walk["rows"] >= max_rows:
                    walk["truncated"] = True
                    break
            break
        except pm.ApiError as err:
            if err.status == 400 and walk["cursor"] and attempt == 1:  # stale cursor after a long pause
                walk.update(cursor=None, bytes=0, rows=0)
                continue
            raise
    walk["done"] = True
    save_state(wallet_dir, state)


def fetch_wallet(wallet, board_row, markets, progress, max_rows):
    wallet_dir = pm.DATA_DIR / "wallets" / wallet
    wallet_dir.mkdir(parents=True, exist_ok=True)
    state_path = wallet_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "end": int(time.time()), "walks": {}, "done": False}
    for name, path, params, make_transform in walks(wallet, state["end"]):
        run_walk(wallet_dir, state, name, path, params, make_transform, max_rows,
                 lambda walk, walk_rows, new: progress.page(wallet, walk, walk_rows, new))

    markets.ensure(compute_stats.wallet_ids(wallet_dir))
    result = compute_stats.wallet_stats(wallet_dir, board_row, markets)
    result["truncated_walks"] = [n for n, w in state["walks"].items() if w.get("truncated")]
    pm.write_json(pm.DATA_DIR / "stats" / f"{wallet}.json", result)
    state["done"] = True
    save_state(wallet_dir, state)
    return result


def existing_rows(wallets):
    rows = []
    for wallet in wallets:
        path = pm.DATA_DIR / "stats" / f"{wallet}.json"
        if path.exists() and compute_stats.is_done(pm.DATA_DIR / "wallets" / wallet):
            rows.append(compute_stats.summary_row(pm.read_json(path)))
    return rows


def run(board_path, wallets=None, workers=8, limit=0, max_rows=0, sheet=None, tick_s=15):
    """Download full history for `wallets` (in that order; default: whole board).

    max_rows=0 means no cap (full history).
    """
    STOP.clear()
    board = {w["wallet"]: w for w in pm.read_json(Path(board_path))["wallets"]}
    order = list(wallets) if wallets is not None else list(board)
    if limit:
        order = order[:limit]
    by_wallet = {w: board.get(w, {"wallet": w}) for w in order}

    done_rows = existing_rows(by_wallet)  # rebuild CSV/sheet from finished wallets so they never duplicate
    (pm.DATA_DIR / "stats_summary.csv").unlink(missing_ok=True)
    compute_stats.append_csv(done_rows)
    if sheet:
        sheet.reset_rows(done_rows)
    done = {r[0] for r in done_rows}
    todo = [w for w in by_wallet if w not in done]
    print(f"{len(by_wallet)} wallets: {len(done)} done, {len(todo)} to fetch", flush=True)

    markets, progress, failures = MarketCache(), Progress(len(by_wallet), len(done)), []
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = {pool.submit(fetch_wallet, w, by_wallet[w], markets, progress, max_rows): w for w in todo}
    try:
        while pending:
            finished, _ = wait(pending, timeout=tick_s, return_when=FIRST_COMPLETED)
            new_rows = []
            for fut in finished:
                wallet = pending.pop(fut)
                try:
                    result = fut.result()
                except Exception as err:  # one bad wallet must not kill a multi-hour run; logged and retried next run
                    progress.finish(wallet, ok=False)
                    failures.append([wallet, repr(err)])
                    print(f"FAIL {wallet}: {err!r}", flush=True)
                    continue
                progress.finish(wallet, ok=True)
                s = result["stats"]
                print(f"[{progress.done}/{progress.total}] {wallet} fills={s.get('fills')} "
                      f"maker={s.get('maker_fill_share')} resolved={s.get('resolved_markets')} "
                      f"edge={s.get('edge_per_bet')}", flush=True)
                new_rows.append(compute_stats.summary_row(result))
            if new_rows:
                compute_stats.append_csv(new_rows)
            if sheet:
                sheet.add_rows(new_rows)
                sheet.flush(progress.snapshot())
            markets.save(min_interval_s=300)
    except KeyboardInterrupt:
        print("stopping: finishing current pages, progress is saved; re-run to resume", flush=True)
        STOP.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        markets.save()
        if sheet:
            sheet.flush(progress.snapshot(), force=True)
        if failures:
            pm.write_json(pm.DATA_DIR / "fetch_failures.json", failures)
            print(f"{len(failures)} failed wallets (see fetch_failures.json); re-run to retry them", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True, help="leaderboard JSON from fetch_leaderboard.py")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N wallets (0 = all)")
    ap.add_argument("--max-rows", type=int, default=0, help="cap rows per walk (0 = full history)")
    args = ap.parse_args()
    run(args.board, workers=args.workers, limit=args.limit, max_rows=args.max_rows)


if __name__ == "__main__":
    main()
