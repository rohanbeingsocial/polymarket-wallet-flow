"""How many distinct wallets actually trade politics?

The whole plan changes depending on the answer. Classifying "every wallet in the niche"
is a $6 job at 100k wallets and a 14-hour job at 1M, and the per-wallet scrape that built
data/wallets/ does not reach either. So measure before designing.

Method: draw a random sample of resolved politics markets, pull each full tape from
/v2/trades?condition_id=... (the market axis, which returns proxy_wallet for every fill,
maker and taker alike), and count distinct wallets. The union over the sample is a floor;
Chao1 on the market-frequency of each wallet estimates the wallets the sample never saw.

    python census.py [--markets 40] [--workers 8] [--cap 60000]
"""
import argparse
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import pm

PATH = "/v2/trades"


def tape(condition_id, cap):
    """Every fill on one market. Returns (wallets Counter, fills, truncated)."""
    wallets, fills = Counter(), 0
    params = {"condition_id": condition_id, "limit": 1000, "taker_only": "false"}
    for rows, cursor in pm.pages(PATH, params):
        for r in rows:
            w = r.get("proxy_wallet")
            if w:
                wallets[w.lower()] += 1
        fills += len(rows)
        if fills >= cap and cursor:
            return wallets, fills, True
    return wallets, fills, False


def chao1(per_wallet_markets):
    """Lower-bound population estimate from how many markets each wallet appeared in."""
    freq = Counter(per_wallet_markets.values())
    f1, f2 = freq.get(1, 0), freq.get(2, 0)
    seen = len(per_wallet_markets)
    if f2 == 0:
        return seen + f1 * (f1 - 1) / 2  # bias-corrected form when no doubletons
    return seen + (f1 * f1) / (2 * f2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap", type=int, default=60000, help="max fills pulled per market")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    markets = pm.read_json(pm.DATA_DIR / "markets.json.gz")
    pool = [cid for cid, m in markets.items()
            if m.get("politics") and m.get("payouts") and m.get("resolved_at")]
    print(f"{len(pool):,} resolved politics markets in the cache", flush=True)
    sample = random.Random(args.seed).sample(pool, min(args.markets, len(pool)))

    seen = Counter()        # wallet -> how many sampled markets it appeared in
    fills_total = 0
    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(tape, cid, args.cap): cid for cid in sample}
        for i, fut in enumerate(as_completed(futures), 1):
            cid = futures[fut]
            try:
                wallets, fills, cut = fut.result()
            except Exception as err:
                print(f"  FAIL {cid[:14]}…: {err!r}"[:110], flush=True)
                continue
            fills_total += fills
            for w in wallets:
                seen[w] += 1
            rows.append((len(wallets), fills, cut, markets[cid].get("question") or ""))
            print(f"  [{i}/{len(sample)}] {len(wallets):>6,} wallets  {fills:>7,} fills"
                  f"{'  (CAPPED)' if cut else ''}  {(markets[cid].get('question') or '')[:58]}", flush=True)

    rows.sort(reverse=True)
    capped = sum(1 for r in rows if r[2])
    print(f"\n{'='*78}")
    print(f"markets sampled      {len(rows):,}  ({capped} hit the {args.cap:,}-fill cap)")
    print(f"fills pulled         {fills_total:,}  in {(time.time()-t0)/60:.1f} min")
    print(f"distinct wallets     {len(seen):,}  (union over the sample)")
    if rows:
        med = sorted(r[0] for r in rows)[len(rows) // 2]
        print(f"wallets per market   median {med:,}   max {rows[0][0]:,}   min {rows[-1][0]:,}")
    once = sum(1 for v in seen.values() if v == 1)
    print(f"seen in 1 market     {once:,} ({once/max(1,len(seen)):.0%})  -> mostly one-market tourists")
    print(f"Chao1 estimate       {chao1(seen):,.0f} politics wallets (lower bound)")
    print(f"\nextrapolated cost to classify at $0.042/1M tokens, ~1.4k tokens/wallet:")
    for n in (len(seen), chao1(seen)):
        print(f"  {n:>12,.0f} wallets  ${n*1400/1e6*0.042:>8,.2f}   {n/1200/60:>6.1f} h at 1,200 req/min")


if __name__ == "__main__":
    main()
