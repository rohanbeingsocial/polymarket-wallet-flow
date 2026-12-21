"""Pull the complete fill tape of every finance market into the fills table.

Market axis: /v2/trades?condition_id= returns every fill on a market, maker and taker, each
with its wallet. It carries no maker flag, so each market is walked twice: the taker-only feed
first, then the full feed, and a full-feed row is a taker fill when it matches a taker row
(multiset match on tx, wallet, token, side, size, price; same method as fetch_wallets.py).

One transaction per market: stream its pages in with COPY, stamp markets.fills_pulled_at,
commit. A crash loses at most the markets in flight, and a re-run continues where it stopped.
Wallet ids are assigned outside that transaction (short autocommit statements), so two
markets that share a wallet never hold its row lock against each other for minutes.

    python pull_fills.py [--workers 10] [--open] [--limit N]
      --open   also (re-)pull open markets, whose tapes are still growing
"""
import argparse
import hashlib
import io
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from psycopg2.extras import execute_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
import pm  # noqa: E402

import db  # noqa: E402

PATH = "/v2/trades"
COLUMNS = "market_id, outcome_idx, wallet_id, is_buy, price, size, ts, is_taker, tx_hash"
_local = threading.local()
_wallet_ids = {}
_wallet_lock = threading.Lock()


def conn(autocommit=False):
    attr = "auto" if autocommit else "tx"
    c = getattr(_local, attr, None)
    if c is None or c.closed:
        c = db.connect()
        c.autocommit = autocommit
        setattr(_local, attr, c)
    return c


def fill_key(r):
    """8-byte hash, not the tuple: a big market has ~1M taker fills held in memory at once."""
    k = f'{r.get("transaction_hash")}|{r.get("proxy_wallet")}|{r.get("token_id")}|{r.get("side")}|' \
        f'{r.get("size")}|{r.get("price")}'
    return int.from_bytes(hashlib.blake2b(k.encode(), digest_size=8).digest(), "big")


def wallet_ids(seen):
    """seen = {wallet: (name, pseudonym)} -> {wallet: id}, creating rows for new wallets."""
    with _wallet_lock:
        missing = sorted(w for w in seen if w not in _wallet_ids)
    if missing:
        with conn(autocommit=True).cursor() as cur:
            execute_values(cur, "INSERT INTO wallets (wallet, name, pseudonym) VALUES %s ON CONFLICT (wallet) DO NOTHING",
                           [(w, *seen[w]) for w in missing], page_size=1000)
            cur.execute("SELECT wallet, id FROM wallets WHERE wallet = ANY(%s)", (missing,))
            found = dict(cur.fetchall())
        with _wallet_lock:
            _wallet_ids.update(found)
    with _wallet_lock:
        return {w: _wallet_ids[w] for w in seen}


def pull(market):
    """market = (id, condition_id, token_ids, outcomes, already_pulled). Returns (fills, takers, skipped)."""
    market_id, cid, token_ids, outcomes, already = market
    token_pos = {t: i for i, t in enumerate(token_ids or [])}
    label_pos = {str(o): i for i, o in enumerate(outcomes or [])}
    params = {"condition_id": cid, "limit": 1000}
    taker = Counter()
    for rows, _ in pm.pages(PATH, {**params, "taker_only": "true"}):
        taker.update(fill_key(r) for r in rows)
    taker_total = sum(taker.values())

    c = conn()
    fills = matched = skipped = 0
    try:
        with c.cursor() as cur:
            if already:  # an open market being refreshed; a never-pulled market has no rows to clear
                cur.execute("DELETE FROM fills WHERE market_id = %s", (market_id,))
            for rows, _ in pm.pages(PATH, {**params, "taker_only": "false"}):
                good = [r for r in rows if r.get("proxy_wallet") and r.get("side") in ("BUY", "SELL")
                        and r.get("timestamp") and r.get("transaction_hash")]
                ids = wallet_ids({r["proxy_wallet"].lower(): (r.get("name") or None, r.get("pseudonym") or None)
                                  for r in good})
                buf = io.StringIO()
                for r in good:
                    idx = token_pos.get(r.get("token_id"), label_pos.get(str(r.get("outcome"))))
                    if idx is None:
                        skipped += 1
                        continue
                    k = fill_key(r)
                    is_taker = taker[k] > 0
                    if is_taker:
                        taker[k] -= 1
                        matched += 1
                    when = datetime.fromtimestamp(r["timestamp"], timezone.utc).isoformat()
                    buf.write(f'{market_id}\t{idx}\t{ids[r["proxy_wallet"].lower()]}\t{"t" if r["side"] == "BUY" else "f"}\t'
                              f'{r.get("price")}\t{r.get("size")}\t{when}\t{"t" if is_taker else "f"}\t'
                              f'\\\\x{r["transaction_hash"][2:]}\n')
                    fills += 1
                buf.seek(0)
                cur.copy_expert(f"COPY fills ({COLUMNS}) FROM STDIN WITH (FORMAT text)", buf)
            cur.execute("UPDATE markets SET fills_pulled_at = now(), fills_count = %s, taker_count = %s WHERE id = %s",
                        (fills, matched, market_id))
        c.commit()
    except Exception:
        c.rollback()
        raise
    if matched != taker_total or skipped:
        print(f"  note {cid[:12]}: {taker_total - matched} taker rows unmatched, {skipped} rows with unknown token",
              flush=True)
    return fills, matched, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    where = "(fills_pulled_at IS NULL OR NOT closed)" if args.open else "(fills_pulled_at IS NULL AND closed)"
    with db.connect() as c, c.cursor() as cur:
        cur.execute(f"""SELECT id, condition_id, token_ids, outcomes, fills_pulled_at IS NOT NULL, volume_usd
                        FROM markets WHERE domain = 'finance' AND {where}
                        ORDER BY volume_usd DESC NULLS LAST {f"LIMIT {args.limit}" if args.limit else ""}""")
        todo = cur.fetchall()
    total_vol = sum(m[5] or 0 for m in todo)
    print(f"{len(todo):,} markets to pull, ${total_vol:,.0f} volume, {args.workers} workers", flush=True)

    t0, done, fills, vol_done, failed = time.time(), 0, 0, 0.0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(pull, m[:5]): m for m in todo}
        for fut in as_completed(futures):
            m = futures[fut]
            try:
                fills += fut.result()[0]
            except Exception as err:
                failed += 1
                print(f"  FAIL {m[1][:14]}: {err!r}"[:180], flush=True)
            done += 1
            vol_done += m[5] or 0
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                share = vol_done / total_vol if total_vol else 0
                print(f"  {done:,}/{len(todo):,} markets  {fills:,} fills  {share:.0%} of volume  "
                      f"{el/60:.1f} min  {failed} failed", flush=True)
    print(f"pulled {fills:,} fills from {done - failed:,} markets in {(time.time()-t0)/60:.1f} min, {failed} failed",
          flush=True)
    if not args.limit:
        with db.connect() as c, c.cursor() as cur:
            cur.execute("""UPDATE wallets w SET first_seen = a.f, last_seen = a.l
                           FROM (SELECT wallet_id, min(ts) f, max(ts) l FROM fills GROUP BY wallet_id) a
                           WHERE w.id = a.wallet_id""")
        print("wallet first/last seen updated", flush=True)


if __name__ == "__main__":
    main()
