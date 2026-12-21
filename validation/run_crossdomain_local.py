"""Run the cross-market download (fetch_crossdomain.py) on this PC instead of Colab. Needs Cloudflare
WARP connected: without it the ISP resets every *.polymarket.com connection.

    python run_crossdomain_local.py smoke   # probe Gamma's category/tags fields + the 3 lightest wallets
    python run_crossdomain_local.py run     # every wallet in crossdomain_wallets.json; resumable
    python run_crossdomain_local.py pack    # parquet pack, copied to stage_c/data/crossdomain/
    python run_crossdomain_local.py markets # Gamma lookup only, over an existing pack's fills; resumable
    python run_crossdomain_local.py bots    # the heavy wallets `run` skipped as bots, in full; resumable
    python run_crossdomain_local.py pack_bots  # their fills as extra shards; then `markets` again

Raw per-wallet files go to validation/data/crossdomain/ (PM_DATA_DIR overrides).
"""
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
os.environ.setdefault("PM_DATA_DIR", str(HERE / "data" / "crossdomain"))

import fetch_crossdomain  # noqa: E402  (after PM_DATA_DIR is set)
import markets  # noqa: E402
import pm  # noqa: E402

markets.PARALLEL = 6  # Gamma lookups; every request still goes through the 20/s gate in markets.py
WALLETS = json.loads((HERE / "crossdomain_wallets.json").read_text())
STAGE_C = HERE.parent / "stage_c" / "data" / "crossdomain"


def smoke():
    rows = pm.get("/v2/trades", {"user": WALLETS[-1], "taker_only": "false", "start": 1, "limit": 2}).get("data") or []
    if rows:
        for closed in ("true", "false"):
            m = pm.get("/markets", {"condition_ids": [rows[0]["condition_id"]], "closed": closed, "include_tag": "true"},
                       base=pm.GAMMA_URL)
            m = m if isinstance(m, list) else m.get("data") or []
            if m:
                print("Gamma:", {k: m[0].get(k) for k in ("conditionId", "category", "closed", "outcomes", "outcomePrices")})
                print("tags:", [t.get("slug") for t in m[0].get("tags") or []])
                break
    fetch_crossdomain.run(WALLETS[-3:], workers=3, tick_s=10)
    for w in WALLETS[-3:]:
        print(pm.read_json(fetch_crossdomain.wallet_dir(w) / "done.json"))


def copy_to_stage_c(out):
    STAGE_C.mkdir(parents=True, exist_ok=True)
    for old in STAGE_C.glob("fills_*.parquet"):
        old.unlink()
    files = [f for f in out.iterdir() if f.is_file()]  # not markets_parts/
    for f in files:
        shutil.copy2(f, STAGE_C / f.name)
    total = sum(f.stat().st_size for f in STAGE_C.iterdir())
    print(f"copied {len(files)} files ({total / 1e6:,.0f} MB) to {STAGE_C}")


def pack():
    copy_to_stage_c(fetch_crossdomain.pack(WALLETS))


HEAVY_N = 4005  # crossdomain_wallets.json lists the heavy wallets first; every fold's heavy set is inside them


def skipped_heavy():
    """Heavy wallets that `run` skipped as > MAX_FILLS lifetime fills, smallest first.

    The skip used today's lifetime count, so their missing cross-market features depended on the
    future (2026-09-27 review). Their skip record is kept as done_skipped.json."""
    out = []
    for w in WALLETS[:HEAVY_N]:
        d = fetch_crossdomain.wallet_dir(w)
        done, kept = d / "done.json", d / "done_skipped.json"
        if done.exists() and pm.read_json(done).get("status") == "skipped_big":
            done.rename(kept)
        if kept.exists():
            out.append((pm.read_json(kept).get("lifetime_fills") or 0, w))
    return [w for _, w in sorted(out)]


def fetch_bots(workers=6):
    """Download the skipped heavy wallets in full, smallest first: the tagger holds ~100 bytes per taker
    fill in memory, so the few multi-million-fill bots end the run instead of overlapping."""
    bots = skipped_heavy()
    fetch_crossdomain.MAX_FILLS = float("inf")
    print(f"{len(bots)} skipped heavy wallets to download in full", flush=True)
    fetch_crossdomain.run(bots, workers=workers)


def pack_bots(shard_rows=1_000_000):
    """Add the bots' fills to xd_pack as fills_bots_NNN.parquet (the main shards stay as they are), and
    rewrite wallets.parquet from every wallet's done.json."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = pm.DATA_DIR / "xd_pack"
    for old in out.glob("fills_bots_*.parquet"):
        old.unlink()
    cols = ("wallet",) + fetch_crossdomain.FIELDS + ("maker",)
    buf, shard, n = {k: [] for k in cols}, 0, 0

    def flush():
        nonlocal buf, shard
        if buf["wallet"]:
            pq.write_table(pa.table(buf), out / f"fills_bots_{shard:03d}.parquet", compression="zstd")
            shard += 1
            buf = {k: [] for k in cols}

    for w in skipped_heavy():
        done = fetch_crossdomain.wallet_dir(w) / "done.json"
        if not done.exists() or pm.read_json(done).get("status") != "done":
            raise SystemExit(f"{w} is not downloaded yet: run `bots` first")
        for f in pm.read_jsonl_gz(fetch_crossdomain.wallet_dir(w) / "fills.jsonl.gz"):
            buf["wallet"].append(w)
            buf["timestamp"].append(int(f["timestamp"]) if f.get("timestamp") is not None else None)
            buf["condition_id"].append(f.get("condition_id"))
            buf["outcome"].append(f.get("outcome"))
            buf["outcome_index"].append(int(f["outcome_index"]) if f.get("outcome_index") is not None else None)
            buf["side"].append(f.get("side"))
            buf["size"].append(fetch_crossdomain._num(f.get("size")))
            buf["price"].append(fetch_crossdomain._num(f.get("price")))
            buf["maker"].append(bool(f.get("maker")))
            n += 1
            if len(buf["wallet"]) >= shard_rows:
                flush()
    flush()
    statuses = []
    for w in WALLETS:
        info = pm.read_json(fetch_crossdomain.wallet_dir(w) / "done.json")
        s = {k: info.get(k) for k in ("wallet", "status", "lifetime_fills", "volume_usdc", "fills", "taker", "end")}
        s["volume_usdc"] = fetch_crossdomain._num(s["volume_usdc"])
        statuses.append(s)
    pq.write_table(pa.Table.from_pylist(statuses), out / "wallets.parquet")
    print(f"packed {n:,} bot fills into {shard} shards; wallets.parquet rewritten ({len(statuses):,} wallets); "
          f"run `markets` next to look up their new markets", flush=True)


MARKET_COLS =("condition_id", "known", "question", "category", "tags", "outcomes", "payouts", "resolved_at", "closed")


def market_row(cid, m):
    """One markets.parquet row, the same fields fetch_crossdomain.pack writes."""
    return {"condition_id": cid, "known": m is not None, "question": m.get("question") if m else None,
            "category": m.get("category") if m else None, "tags": json.dumps(m.get("tags")) if m else None,
            "outcomes": json.dumps(m.get("outcomes")) if m else None,
            "payouts": json.dumps(m.get("payouts")) if m else None,
            "resolved_at": m.get("resolved_at") if m else None, "closed": bool(m.get("closed")) if m else None}


def lookup_markets(chunk=20_000, concurrency=16):
    """Gamma facts for every market in an existing pack's fills, written as it goes.

    pack() keeps every market in one in-memory cache and rewrites it every 20k lookups, which is fine
    for ~100k markets but not for the ~2M these wallets touched (mostly short-lived crypto markets).
    Here each chunk of 20k lookups goes to its own parquet part, a restart skips the ids already in a
    part, and the parts are merged into xd_pack/markets.parquet at the end. Markets still open are
    stored as open: the features only count results resolved before each cutoff (<= 2026-09-14).
    """
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = pm.DATA_DIR / "xd_pack"
    parts = out / "markets_parts"
    parts.mkdir(exist_ok=True)
    ids = [r[0] for r in duckdb.sql(f"SELECT DISTINCT condition_id FROM read_parquet('{(out / 'fills_*.parquet').as_posix()}') "
                                    "WHERE condition_id IS NOT NULL ORDER BY 1").fetchall()]
    done = set()
    for f in parts.glob("part_*.parquet"):
        done.update(pq.read_table(f, columns=["condition_id"]).column(0).to_pylist())
    n_part = len(list(parts.glob("part_*.parquet")))
    cache_path = pm.DATA_DIR / "markets.json.gz"  # closed markets pack() already looked up
    if cache_path.exists() and n_part == 0:
        cached = pm.read_json(cache_path)
        rows = [market_row(c, m) for c, m in cached.items() if c not in done]
        if rows:
            pq.write_table(pa.Table.from_pylist(rows), parts / "part_0000.parquet", compression="zstd")
            done.update(r["condition_id"] for r in rows)
            n_part = 1
        print(f"{len(rows):,} markets reused from {cache_path.name}", flush=True)
        del cached, rows
    todo = [c for c in ids if c not in done]
    print(f"{len(ids):,} markets in the fills, {len(done):,} already looked up, {len(todo):,} to do", flush=True)

    markets._gamma_slots = threading.Semaphore(concurrency)  # starts stay paced at 20/s by markets.gamma_get
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            batches = [part[j:j + markets.BATCH] for j in range(0, len(part), markets.BATCH)]
            found = {}
            for f in pool.map(markets.MarketCache._lookup, batches):
                found.update(f)
            rows = [market_row(c, found.get(c)) for c in part]
            pq.write_table(pa.Table.from_pylist(rows), parts / f"part_{n_part:04d}.parquet", compression="zstd")
            n_part += 1
            k, el = min(i + chunk, len(todo)), time.time() - t0
            print(f"{time.strftime('%H:%M:%S')}  looked up {k:,}/{len(todo):,} ({sum(r['known'] for r in rows):,} of this "
                  f"chunk known), {k / el * 60:,.0f}/min, ETA {(len(todo) - k) / (k / el) / 60:.0f} min", flush=True)
    # one fixed schema: a part whose column is all-null (e.g. no category in 20k markets) reads as type null
    schema = pa.schema([("condition_id", pa.string()), ("known", pa.bool_()), ("question", pa.string()),
                        ("category", pa.string()), ("tags", pa.string()), ("outcomes", pa.string()),
                        ("payouts", pa.string()), ("resolved_at", pa.string()), ("closed", pa.bool_())])
    table = pa.concat_tables(pq.read_table(f).select(list(MARKET_COLS)).cast(schema)
                             for f in sorted(parts.glob("part_*.parquet")))
    got = table.column("condition_id").to_pylist()
    assert len(got) == len(set(got)) and set(got) >= set(ids), "markets parts: duplicates or missing ids"
    pq.write_table(table, out / "markets.parquet", compression="zstd")
    known = sum(table.column("known").to_pylist())
    print(f"wrote {out / 'markets.parquet'}: {table.num_rows:,} markets, {known:,} known to Gamma", flush=True)
    copy_to_stage_c(out)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    print(f"data dir: {pm.DATA_DIR}; {len(WALLETS):,} wallets")
    {"smoke": smoke, "run": lambda: fetch_crossdomain.run(WALLETS, workers=8), "pack": pack,
     "markets": lookup_markets, "bots": fetch_bots, "pack_bots": pack_bots}[step]()
