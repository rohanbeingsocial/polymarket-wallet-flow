"""WORK.md step 6: what a taker round trip really costs on open finance markets, read off the CLOB book.

The backtest assumed a 1-cent round trip. Here, for every open finance market that traded in the
last 7 days, the first outcome's book (the other outcome's book is its mirror) gives, per share:

  spread      best ask - best bid
  slip(S)     cost of a taker order of $S walked through the book, against the mid:
              buy = VWAP - mid, sell = mid - VWAP (order size in shares = S / mid on both sides)
  fee         rate * p * (1 - p) per crossing, with the market's own rate (markets.fee_rate,
              from Gamma's feeSchedule; 0 when fees are off). Takers pay it, makers never do.
  round trip  slip_buy(S) + slip_sell(S) + 2 * fee

The yardstick is the finance 1h drift after a large taker order: +0.0113 per share gross
(domain_scan.py, 150 resolved markets, t+3.1). A bucket whose round trip is above that loses money.

Buckets: price band (distance of the mid from 0/1, so 0.30 and 0.70 share a band) x liquidity
(taker $ in the last 7 days, from the fills table). The book is read --snapshots times, --every
seconds apart; each market gets the median of its snapshots, then a bucket reports the median
across markets (one market, one vote) and the mean weighted by 7-day taker $ (where trades happen).

    python spreads.py [--snapshots 6] [--every 600] [--min-usd 1000]
writes data/spreads.json
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage_a"))
sys.path.insert(0, str(HERE.parent / "stage_b"))
import db  # noqa: E402
import live  # noqa: E402  (only for the board's own market list)

BOOKS_URL = "https://clob.polymarket.com/books"
CHUNK = 100  # token ids per /books request
SIZES = (100, 500, 2000)
DRIFT_1H = 0.0113  # finance, domain_scan.py
BANDS = ((0.0, 0.05, "<5%"), (0.05, 0.15, "5-15%"), (0.15, 0.35, "15-35%"), (0.35, 0.5001, "35-65%"))
LIQUIDITY = ((0, 1e4, "under $10k"), (1e4, 1e5, "$10k-100k"), (1e5, float("inf"), "$100k+"))


def open_markets(min_usd):
    with db.connect() as c, c.cursor() as cur:
        cur.execute("""SELECT m.id, m.question, m.token_ids, m.fee_rate,
                              coalesce((SELECT sum(f.price * f.size) FROM fills f
                                        WHERE f.market_id = m.id AND f.is_taker AND f.ts > now() - interval '7 days'), 0)
                       FROM markets m
                       WHERE m.domain = 'finance' AND NOT m.closed AND (m.end_at IS NULL OR m.end_at > now())""")
        return [{"id": i, "question": q, "token": t[0], "fee_rate": float(r or 0), "usd_7d": float(u)}
                for i, q, t, r, u in cur.fetchall() if t and u >= min_usd]


def post_books(tokens):
    body = json.dumps([{"token_id": t} for t in tokens]).encode()
    for attempt in range(1, 7):
        req = urllib.request.Request(BOOKS_URL, data=body, headers={"Content-Type": "application/json",
                                                                    "User-Agent": "pm-validation/0.2"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 6:
                raise
            time.sleep(2 ** attempt)


def walk(levels, shares):
    """VWAP of taking `shares` from price-sorted levels (best first); None if the book is too thin."""
    got = cost = 0.0
    for price, size in levels:
        take = min(size, shares - got)
        got += take
        cost += take * price
        if got >= shares - 1e-9:
            return cost / got
    return None


def measure(book, fee_rate):
    bids = sorted(((float(x["price"]), float(x["size"])) for x in book.get("bids") or []), reverse=True)
    asks = sorted((float(x["price"]), float(x["size"])) for x in book.get("asks") or [])
    if not bids or not asks:
        return None
    bid, ask = bids[0][0], asks[0][0]
    mid = (bid + ask) / 2
    fee = fee_rate * mid * (1 - mid)
    row = {"mid": mid, "spread": ask - bid, "fee": fee, "tick": float(book.get("tick_size") or 0)}
    for s in SIZES:
        q = s / mid
        vb, vs = walk(asks, q), walk(bids, q)
        row[f"rt_{s}"] = None if vb is None or vs is None else (vb - mid) + (mid - vs) + 2 * fee
    return row


def snapshot(markets):
    by_token = {m["token"]: m for m in markets}
    out = {}
    tokens = list(by_token)
    for i in range(0, len(tokens), CHUNK):
        for book in post_books(tokens[i:i + CHUNK]):
            m = by_token.get(book.get("asset_id"))
            row = m and measure(book, m["fee_rate"])
            if row:
                out[m["id"]] = row
    return out


def bucket_of(x, table):
    return next(name for lo, hi, name in table if lo <= x < hi)


def summarise(rows, key):
    """Median across markets and 7-day-taker-$-weighted mean, over rows with a value for `key`."""
    have = [r for r in rows if r.get(key) is not None]
    if not have:
        return None, None, 0
    w = sum(r["usd_7d"] for r in have)
    return statistics.median(r[key] for r in have), sum(r[key] * r["usd_7d"] for r in have) / w, len(have)


def fmt(v, spec="+.4f"):
    return "      —" if v is None else format(v, spec)


def table(title, rows, groups):
    print(f"\n{title}")
    print(f"{'':22} {'mkts':>5} {'spread':>7} {'fee/x':>7} " + " ".join(f"{'rt $' + str(s):>8}" for s in SIZES)
          + f" {'rt $500 vw':>10} {'net 1h':>8}")
    for name, sel in groups:
        if not sel:
            continue
        spread = summarise(sel, "spread")[0]
        fee = summarise(sel, "fee")[0]
        rts = [summarise(sel, f"rt_{s}")[0] for s in SIZES]
        vw = summarise(sel, "rt_500")[1]
        # the drift was measured on 5-95% tokens only, so a long-shot group has nothing to be compared to
        comparable = vw is not None and all(r["band"] != BANDS[0][2] for r in sel)
        print(f"{name:22} {len(sel):5} {fmt(spread, '.4f'):>7} {fmt(fee, '.4f'):>7} "
              + " ".join(f"{fmt(v, '.4f'):>8}" for v in rts)
              + f" {fmt(vw, '.4f'):>10} {fmt(DRIFT_1H - vw) if comparable else '    n/a':>8}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", type=int, default=6)
    ap.add_argument("--every", type=float, default=600, help="seconds between book snapshots")
    ap.add_argument("--min-usd", type=float, default=1000, help="7-day taker $ for a market to count")
    args = ap.parse_args()
    t0 = time.time()
    markets = open_markets(args.min_usd)
    board = {m["id"] for m in live.load_markets()}
    print(f"{len(markets):,} open finance markets with >= ${args.min_usd:,.0f} taker $ in 7 days "
          f"({sum(m['id'] in board for m in markets)} on the board)", flush=True)

    snaps = []
    for k in range(args.snapshots):
        if k:
            time.sleep(max(0.0, t0 + k * args.every - time.time()))
        snaps.append(snapshot(markets))
        print(f"  snapshot {k + 1}/{args.snapshots}: {len(snaps[-1]):,} books  {(time.time() - t0) / 60:.1f} min", flush=True)

    rows = []
    for m in markets:
        seen = [s[m["id"]] for s in snaps if m["id"] in s]
        if not seen:
            continue
        row = {"id": m["id"], "question": m["question"], "usd_7d": m["usd_7d"], "fee_rate": m["fee_rate"],
               "board": m["id"] in board, "snapshots": len(seen)}
        for key in ("mid", "spread", "fee", "tick") + tuple(f"rt_{s}" for s in SIZES):
            vals = [x[key] for x in seen if x[key] is not None]
            row[key] = statistics.median(vals) if vals else None
        row["band"] = bucket_of(min(row["mid"], 1 - row["mid"]), BANDS)
        row["liquidity"] = bucket_of(m["usd_7d"], LIQUIDITY)
        rows.append(row)

    print(f"\nper share; rt = round trip (walk the book in and out + 2 taker fees) at the median mid;"
          f"\nnet 1h = finance 1h drift {DRIFT_1H:+.4f} minus the 7-day-$-weighted $500 round trip"
          f"\n(n/a for groups with tokens under 5% or over 95%: the drift sample left those out)")
    inside = [r for r in rows if r["band"] != BANDS[0][2]]
    table("ALL", rows, [("all markets", rows), ("5-95% (drift sample)", inside),
                        ("board markets", [r for r in rows if r["board"]]),
                        ("board, 5-95%", [r for r in inside if r["board"]])])
    table("BY PRICE BAND (distance from 0 or 1)", rows, [(b, [r for r in rows if r["band"] == b]) for *_, b in BANDS])
    table("BY LIQUIDITY (7-day taker $)", rows, [(b, [r for r in rows if r["liquidity"] == b]) for *_, b in LIQUIDITY])
    table("BY FEE RATE", rows, [(f"rate {x:.2f}", [r for r in rows if r["fee_rate"] == x])
                                for x in sorted({r["fee_rate"] for r in rows})])
    grid = [(f"{b} {liq}", [r for r in rows if r["band"] == b and r["liquidity"] == liq])
            for *_, b in BANDS for *_, liq in LIQUIDITY]
    table("PRICE BAND x LIQUIDITY", rows, grid)

    print("\nBOARD MARKETS")
    for r in sorted((r for r in rows if r["board"]), key=lambda r: -r["usd_7d"]):
        print(f"  {r['mid']:6.3f}  spread {r['spread']:.3f}  fee/x {r['fee']:.4f}  rt $500 {fmt(r['rt_500'], '.4f')}  "
              f"7d ${r['usd_7d']:>10,.0f}  {r['question'][:70]}")

    out = HERE / "data" / "spreads.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"taken_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                               "snapshots": args.snapshots, "every_s": args.every, "drift_1h": DRIFT_1H,
                               "markets": rows}, indent=1))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
