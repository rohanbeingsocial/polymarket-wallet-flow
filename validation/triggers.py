"""Every copyable trade on the tape: taker BUY fills in politics markets that later resolved.

A maker fill cannot be copied. By the time a passive limit order prints, the price has
already come to it, so following one is buying after the move. Only fills where the wallet
crossed the spread carry a decision we could have acted on, and 87.5% of informed-wallet
fills fail that test, so this is where most of the tape is thrown away.

The scan is over every downloaded wallet at once (40M fills, one pass) and the result is
reused by every fold and every control group:

    python triggers.py [--start 2025-09-01]
writes <data>/triggers.jsonl.gz
"""
import argparse
import gzip
import json
import time
from datetime import datetime, timezone

import compute_stats
import pit
import pm

FIELDS = ("wallet", "ts", "condition_id", "token_id", "outcome", "idx", "price", "size",
          "notional", "outcome_value", "resolved_at", "title")


def outcome_value(book_like, market):
    """Settlement value of the token bought, with the index resolved by label (see pit)."""
    payouts = market.get("payouts")
    idx = pit.outcome_index(book_like, market)
    if not payouts or idx is None or not 0 <= idx < len(payouts) or not sum(payouts):
        return None, idx
    return payouts[idx] / sum(payouts), idx


def scan(start_ts, markets, wallets=None):
    wallets = wallets or sorted(p for p in (pm.DATA_DIR / "wallets").iterdir() if compute_stats.is_done(p))
    t0, kept, seen = time.time(), 0, 0
    out_path = pm.DATA_DIR / "triggers.jsonl.gz"
    with gzip.open(out_path, "wt", encoding="utf-8") as out:
        for i, d in enumerate(wallets, 1):
            for f in compute_stats.iter_fills(d):
                ts = f.get("timestamp")
                seen += 1
                if not ts or ts < start_ts or f.get("maker") or f.get("side") != "BUY":
                    continue
                market = markets.get(f.get("condition_id"))
                if not market or not market.get("politics") or not market.get("payouts"):
                    continue
                resolved = compute_stats.parse_time(market.get("resolved_at"))
                if resolved is None or resolved <= ts:
                    continue  # already settled when they bought: nothing to ride
                value, idx = outcome_value(f, market)
                if value is None:
                    continue
                size, price = f.get("size") or 0, f.get("price") or 0
                if size <= 0 or not 0 < price <= 1:
                    continue
                out.write(json.dumps({
                    "wallet": d.name, "ts": ts, "condition_id": f["condition_id"], "token_id": f["token_id"],
                    "outcome": f.get("outcome"), "idx": idx, "price": round(price, 6), "size": round(size, 4),
                    "notional": round(size * price, 4), "outcome_value": value,
                    "resolved_at": int(resolved), "title": f.get("title") or ""}) + "\n")
                kept += 1
            if i % 100 == 0:
                print(f"  {i}/{len(wallets)} wallets, {seen:,} fills, {kept:,} triggers, "
                      f"{time.time()-t0:.0f}s", flush=True)
    print(f"{kept:,} triggers from {seen:,} fills -> {out_path} ({(time.time()-t0)/60:.1f} min)", flush=True)
    return out_path


def load(start_ts=0, min_notional=0.0, wallets=None):
    path = pm.DATA_DIR / "triggers.jsonl.gz"
    keep = set(wallets) if wallets is not None else None
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["ts"] < start_ts or r["notional"] < min_notional:
                continue
            if keep is not None and r["wallet"] not in keep:
                continue
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-09-01", help="earliest fill date to keep")
    args = ap.parse_args()
    start_ts = datetime.fromisoformat(args.start + "T00:00:00+00:00").timestamp()
    markets = pm.read_json(pm.DATA_DIR / "markets.json.gz")
    print(f"markets: {len(markets):,}; scanning fills from {args.start}", flush=True)
    scan(start_ts, markets)


if __name__ == "__main__":
    main()
