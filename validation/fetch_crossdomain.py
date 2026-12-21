"""Every tracked wallet's trades in ALL Polymarket categories, for Stage C's cross-market wallet
features (stage_c/reports/phase2_prereg.md SS8). Runs on Colab: Polymarket is ISP-blocked locally.

Per wallet, in <data>/xd_wallets/<address>/:
  taker.jsonl.gz  hashes of the wallet's taker fills (taker_only=true walk)
  fills.jsonl.gz  every fill since its first trade: timestamp, condition_id, outcome, outcome_index,
                  side, size, price, maker flag, fill hash
  state.json      cursor + byte offset per walk (fetch_wallets.run_walk), so a disconnect resumes
  done.json       written last: marks the wallet finished, or skipped as a bot / market maker
/v2/positions is NOT used: it reports CURRENT aggregates, which leak the future (CLAUDE.md trap 1).
Fills are tagged maker/taker the same way as fetch_wallets (multiset match against the taker walk).

pack() then writes a few parquet files for download, and looks up every market the wallets touched
on Gamma (category, tags, outcome labels, payouts, resolution time):
  <data>/xd_pack/fills_NNN.parquet   wallet + the fill fields above
  <data>/xd_pack/markets.parquet     one row per condition_id
  <data>/xd_pack/wallets.parquet     per wallet: status, lifetime fills, volume, rows downloaded

Colab:  fetch_crossdomain.run(wallets, workers=8); fetch_crossdomain.pack(wallets)
"""
import json
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import markets
import pm
from fetch_wallets import STOP, Progress, fill_hash, run_walk

MAX_FILLS = 200_000  # lifetime fills above this: high-frequency bot or market maker; profile only
FIELDS = ("timestamp", "condition_id", "outcome", "outcome_index", "side", "size", "price")


def wallet_dir(wallet):
    return pm.DATA_DIR / "xd_wallets" / wallet


def make_tagger(wdir):
    """Tag fills maker/taker against the taker-walk hashes; resumes from the fills already on disk."""
    taker = Counter(pm.read_jsonl_gz(wdir / "taker.jsonl.gz"))
    for f in pm.read_jsonl_gz(wdir / "fills.jsonl.gz"):
        if not f["maker"]:
            taker[f["h"]] -= 1

    def tag(rows):
        out = []
        for r in rows:
            h = fill_hash(r)
            fill = {k: r.get(k) for k in FIELDS}
            fill["maker"] = taker[h] <= 0
            if taker[h] > 0:
                taker[h] -= 1
            fill["h"] = h
            out.append(fill)
        return out
    return tag


def walks(wallet, end_ts):
    """Taker walk first (hashes only), then every fill; both share one fixed `end` timestamp."""
    trades = {"user": wallet, "start": 1, "end": end_ts, "limit": 1000}  # start=1: full history
    return [("taker", "/v2/trades", {**trades, "taker_only": "true"},
             lambda d: lambda rows: [fill_hash(r) for r in rows]),
            ("fills", "/v2/trades", {**trades, "taker_only": "false"}, make_tagger)]


def fetch_one(wallet, progress):
    wdir = wallet_dir(wallet)
    done = wdir / "done.json"
    if done.exists():
        return pm.read_json(done)
    wdir.mkdir(parents=True, exist_ok=True)
    body = pm.get("/v2/user-volume", {"user": wallet})
    vol = (body.get("data") if isinstance(body, dict) and "data" in body else body) or {}
    n = vol.get("trade_count")
    result = {"wallet": wallet, "lifetime_fills": n, "volume_usdc": vol.get("volume_usdc")}
    if isinstance(n, (int, float)) and n > MAX_FILLS:
        result["status"] = "skipped_big"
    else:
        state_path = wdir / "state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {"end": int(time.time()), "walks": {}}
        for name, path, params, make_transform in walks(wallet, state["end"]):
            run_walk(wdir, state, name, path, params, make_transform, 0,
                     lambda walk, rows, new: progress.page(wallet, walk, rows, new))
        result.update(status="done", end=state["end"], fills=state["walks"]["fills"]["rows"],
                      taker=state["walks"]["taker"]["rows"])
    pm.write_json(done, result)  # written last: its presence marks the wallet finished
    return result


def run(wallets, workers=8, tick_s=60):
    """Download every wallet in `wallets` (in that order). Resumable: finished wallets are skipped."""
    STOP.clear()
    todo = [w for w in wallets if not (wallet_dir(w) / "done.json").exists()]
    progress = Progress(len(wallets), len(wallets) - len(todo))
    print(f"{len(wallets)} wallets: {len(wallets) - len(todo)} done, {len(todo)} to fetch", flush=True)
    failures, pending, queue = [], {}, iter(todo)
    pool = ThreadPoolExecutor(max_workers=workers)

    def submit():
        w = next(queue, None)
        if w is not None:
            pending[pool.submit(fetch_one, w, progress)] = w

    for _ in range(workers * 2):
        submit()
    try:
        while pending:
            finished, _ = wait(pending, timeout=tick_s, return_when=FIRST_COMPLETED)
            for fut in finished:
                w = pending.pop(fut)
                try:
                    fut.result()
                    progress.finish(w, ok=True)
                except Exception as err:  # one bad wallet must not kill a multi-hour run; retried next run
                    progress.finish(w, ok=False)
                    failures.append([w, repr(err)])
                    print(f"FAIL {w}: {err!r}", flush=True)
                submit()
            el = time.time() - progress.started
            print(f"{time.strftime('%H:%M:%S')}  {progress.done}/{progress.total} wallets done, {progress.failed} failed, "
                  f"{progress.rows:,} rows this run ({progress.rows / max(el, 1):,.0f}/s), {el / 60:.0f} min", flush=True)
    except KeyboardInterrupt:
        print("stopping: finishing current pages, progress is saved; re-run to resume", flush=True)
        STOP.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        if failures:
            pm.write_json(pm.DATA_DIR / "xd_failures.json", failures)
            print(f"{len(failures)} failed wallets (xd_failures.json); re-run this cell to retry them", flush=True)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def pack(wallets, shard_rows=1_000_000):
    """Parquet files for download: fills shards, per-wallet status, and Gamma facts per market."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = pm.DATA_DIR / "xd_pack"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("fills_*.parquet"):
        old.unlink()
    cols = ("wallet",) + FIELDS + ("maker",)
    buf, shard, cids, statuses = {k: [] for k in cols}, 0, set(), []

    def flush():
        nonlocal buf, shard
        if buf["wallet"]:
            pq.write_table(pa.table(buf), out / f"fills_{shard:03d}.parquet", compression="zstd")
            shard += 1
            buf = {k: [] for k in cols}

    for i, w in enumerate(wallets):
        done = wallet_dir(w) / "done.json"
        if not done.exists():
            continue
        info = pm.read_json(done)
        statuses.append({k: info.get(k) for k in ("wallet", "status", "lifetime_fills", "volume_usdc", "fills", "taker", "end")})
        if info.get("status") != "done":
            continue
        for f in pm.read_jsonl_gz(wallet_dir(w) / "fills.jsonl.gz"):
            buf["wallet"].append(w)
            buf["timestamp"].append(int(f["timestamp"]) if f.get("timestamp") is not None else None)
            buf["condition_id"].append(f.get("condition_id"))
            buf["outcome"].append(f.get("outcome"))
            buf["outcome_index"].append(int(f["outcome_index"]) if f.get("outcome_index") is not None else None)
            buf["side"].append(f.get("side"))
            buf["size"].append(_num(f.get("size")))
            buf["price"].append(_num(f.get("price")))
            buf["maker"].append(bool(f.get("maker")))
            cids.add(f.get("condition_id"))
        if len(buf["wallet"]) >= shard_rows:
            flush()
        if (i + 1) % 2000 == 0:
            print(f"packed {i + 1}/{len(wallets)} wallets, {shard} shards", flush=True)
    flush()
    for s in statuses:
        s["volume_usdc"] = _num(s["volume_usdc"])
    pq.write_table(pa.Table.from_pylist(statuses), out / "wallets.parquet")
    cids.discard(None)
    print(f"{len(statuses)} wallets, {shard} fill shards, {len(cids):,} distinct markets; looking them up on Gamma", flush=True)

    cache = markets.MarketCache()
    todo = sorted(cids)
    for i in range(0, len(todo), 20_000):
        cache.ensure(todo[i:i + 20_000])
        cache.save()
        print(f"markets looked up: {min(i + 20_000, len(todo)):,}/{len(todo):,}", flush=True)
    rows = []
    for c in todo:
        m = cache.get(c)
        rows.append({"condition_id": c, "known": m is not None,
                     "question": m.get("question") if m else None,
                     "category": m.get("category") if m else None,
                     "tags": json.dumps(m.get("tags")) if m else None,
                     "outcomes": json.dumps(m.get("outcomes")) if m else None,
                     "payouts": json.dumps(m.get("payouts")) if m else None,
                     "resolved_at": m.get("resolved_at") if m else None,
                     "closed": bool(m.get("closed")) if m else None})
    pq.write_table(pa.Table.from_pylist(rows), out / "markets.parquet")
    print(f"wrote {out}: {shard} fill shards, wallets.parquet, markets.parquet "
          f"({sum(r['known'] for r in rows):,} of {len(rows):,} markets known to Gamma)", flush=True)
    return out
