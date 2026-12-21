"""Build the per-wallet state Jev will read, from the fills table. Code only; no network.

For every wallet that traded the target markets (default: the five October 2026 FOMC markets),
fold its whole finance history before --as-of into one wallet_snapshots row:

  stats        the same definitions as the backtest (validation/pit.py): resolved markets, win
               rate, avg entry, edge per bet (outcome minus entry price) and its t-stat, maker
               share, both-sides share, median hold, realized PnL.
  prior        the directional habit that lets a live trade read as surprise or routine:
               YES-vs-NO habit, underdog-vs-favourite habit, and a dove/hawk lean on Fed rate
               markets (a hawk buying "cut" is news; a dove doing it is not).
  size_profile median and p90 fill size, typical exposure per market, a size bucket.
  sample_bets  the 12 most recent resolved bets with their market text.

Point in time: only fills before as_of, and a bet counts only if its market resolved before
as_of. Rows are append-only; re-running with the same as_of is a no-op.

    python build_snapshots.py [--as-of 2026-09-25T00:00:00Z] [--target "%after the October 2026 meeting%"]
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

from psycopg2.extras import Json, execute_values

import db

MIN_RESOLVED_FOR_JEV = 5
SAMPLE_BETS = 12
BATCH = 500  # wallets per SQL round trip


def fed_direction(question):
    """+1 if YES on this market means easier policy (a cut), -1 if tighter, 0 if not a rate call."""
    q = (question or "").lower()
    if "fed" not in q or not any(w in q for w in ("rate", "bps", "fomc")):
        return 0
    easier = any(w in q for w in ("decrease", "cut", "lower"))
    tighter = any(w in q for w in ("increase", "hike", "raise"))
    if easier == tighter:
        return 0  # "no change", or both words: not a one-way call
    sign = 1 if easier else -1
    return -sign if q.startswith("will no ") or " no fed rate cut" in q else sign


def edge_stats(bets):
    if not bets:
        return {"resolved_bets": 0, "resolved_markets": 0}
    edges = [b["edge"] for b in bets]
    prices = [b["price"] for b in bets]
    cost = sum(b["cost"] for b in bets)
    mean = statistics.fmean(edges)
    sd = statistics.stdev(edges) if len(edges) >= 3 else 0
    return {
        "resolved_bets": len(bets),
        "resolved_markets": len({b["market_id"] for b in bets}),
        "win_rate": sum(b["value"] >= 0.99 for b in bets) / len(bets),
        "avg_entry_price": statistics.fmean(prices),
        "edge_per_bet": mean,
        "edge_t_stat": mean / (sd / len(edges) ** 0.5) if sd > 0 else None,
        "return_on_cost_if_held": sum(b["shares"] * b["edge"] for b in bets) / cost if cost else None,
        "longshot_share": sum(p < 0.15 for p in prices) / len(prices),
        "favorite_share": sum(p > 0.85 for p in prices) / len(prices),
    }


def r4(v):
    return round(v, 4) if isinstance(v, float) else v


def snapshot(fill_row, books, markets, as_of_ts):
    bets, holds, sides = [], [], defaultdict(set)
    yes_cost = binary_cost = under_cost = buy_cost_all = 0.0
    fed_cost, fed_lean, fed_markets = 0.0, 0.0, set()
    for b in books:
        m = markets[b["market_id"]]
        if not b["buy_size"]:
            continue
        price = b["buy_cost"] / b["buy_size"]
        sides[b["market_id"]].add(b["outcome_idx"])
        buy_cost_all += b["buy_cost"]
        under_cost += b["buy_cost"] if price < 0.5 else 0.0
        outcomes = m["outcomes"] or []
        if [str(o).lower() for o in outcomes] == ["yes", "no"]:
            binary_cost += b["buy_cost"]
            yes_cost += b["buy_cost"] if b["outcome_idx"] == 0 else 0.0
            d = m["fed_dir"]
            if d:
                fed_cost += b["buy_cost"]
                fed_lean += b["buy_cost"] * (d if b["outcome_idx"] == 0 else -d)
                fed_markets.add(b["market_id"])
        payouts, resolved = m["payouts"], m["resolved_ts"]
        if not payouts or resolved is None or resolved >= as_of_ts or not sum(payouts) \
                or not 0 <= b["outcome_idx"] < len(payouts) or not 0 < price <= 1:
            continue
        value = payouts[b["outcome_idx"]] / sum(payouts)
        held = max(0.0, b["buy_size"] - b["sell_size"])
        hold = (resolved - b["first_buy"]) / 3600 if b["first_buy"] else None
        if hold is not None:
            holds.append(hold)
        bets.append({"market_id": b["market_id"], "outcome_idx": b["outcome_idx"], "price": price,
                     "shares": b["buy_size"], "cost": b["buy_cost"],
                     "value": value, "edge": value - price, "last_ts": b["last_ts"],
                     "pnl": b["sell_proceeds"] + value * held - b["buy_cost"]})

    n, notional = fill_row["fills"], fill_row["notional"] or 0.0
    stats = {
        **edge_stats(bets),
        "realized_pnl_usdc": sum(b["pnl"] for b in bets),
        "median_hold_hours": statistics.median(holds) if holds else None,
        "both_sides_share": sum(len(s) >= 2 for s in sides.values()) / len(sides) if sides else None,
        "fills": n,
        "maker_fill_share": fill_row["maker_fills"] / n if n else None,
        "maker_notional_share": (fill_row["maker_notional"] or 0) / notional if notional else None,
        "taker_buy_share": fill_row["taker_buys"] / n if n else None,
        "buy_share": fill_row["buys"] / n if n else None,
        "notional_usdc": notional,
        "markets_traded": fill_row["markets"],
        "active_days": fill_row["days"],
        "first_fill": fill_row["first_ts"].date().isoformat(),
        "last_fill": fill_row["last_ts"].date().isoformat(),
    }
    prior = {
        "yes_share": yes_cost / binary_cost if binary_cost else None,          # habit of backing "it happens"
        "underdog_share": under_cost / buy_cost_all if buy_cost_all else None,  # buys below 0.5: contrarian habit
        "fed_lean": fed_lean / fed_cost if fed_cost else None,                  # +1 always dovish, -1 always hawkish
        "fed_markets": len(fed_markets),
        "longshot_share": stats.get("longshot_share"),
        "favorite_share": stats.get("favorite_share"),
    }
    exposures = sorted(b["buy_cost"] for b in books if b["buy_cost"])
    median_exposure = statistics.median(exposures) if exposures else 0.0
    size_profile = {
        "median_fill_usdc": fill_row["p50_fill"], "p90_fill_usdc": fill_row["p90_fill"],
        "median_exposure_per_outcome_usdc": median_exposure,
        "bucket": ("whale" if median_exposure >= 10000 else "large" if median_exposure >= 1000
                   else "medium" if median_exposure >= 100 else "small"),
    }
    recent = sorted(bets, key=lambda b: b["last_ts"], reverse=True)[:SAMPLE_BETS]
    def label(b):
        outcomes = markets[b["market_id"]]["outcomes"] or []
        return outcomes[b["outcome_idx"]] if b["outcome_idx"] < len(outcomes) else None

    sample = [{"market": markets[b["market_id"]]["question"], "bought": label(b),
               "entry_price": round(b["price"], 3), "cost_usdc": round(b["cost"], 2),
               "result": "won" if b["value"] >= 0.99 else "lost", "edge": round(b["edge"], 3)} for b in recent]
    clean = lambda d: {k: r4(v) for k, v in d.items()}
    return clean(stats), clean(prior), clean(size_profile), sample


def state_hash(stats, prior, size_profile, sample):
    blob = json.dumps({"stats": stats, "prior": prior, "size": size_profile, "sample": sample}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00Z"))
    ap.add_argument("--target", default="%after the October 2026 meeting%",
                    help="ILIKE pattern on market question selecting whose wallets to snapshot")
    ap.add_argument("--top", type=int, default=0, metavar="N",
                    help="instead of --target: the N wallets that traded the most distinct finance markets in the "
                         "90 days before as_of (ties: more taker $). These are the wallets a live market will show.")
    ap.add_argument("--dry-run", type=int, default=0, metavar="N",
                    help="compute N wallets and print them; write nothing")
    args = ap.parse_args()
    as_of = datetime.fromisoformat(args.as_of.replace("Z", "+00:00"))
    as_of_ts = as_of.timestamp()
    t0 = time.time()

    with db.connect() as c, c.cursor() as cur:
        cur.execute("SELECT id, question, outcomes, payouts, resolved_at FROM markets WHERE domain = 'finance'")
        markets = {i: {"question": q, "outcomes": o, "payouts": p, "fed_dir": fed_direction(q),
                       "resolved_ts": r.timestamp() if r else None} for i, q, o, p, r in cur.fetchall()}
        if args.top:
            cur.execute("""SELECT wallet_id FROM fills WHERE ts >= %s - interval '90 days' AND ts < %s
                           GROUP BY wallet_id
                           ORDER BY count(DISTINCT market_id) DESC,
                                    coalesce(sum(price * size) FILTER (WHERE is_taker), 0) DESC
                           LIMIT %s""", (as_of, as_of, args.top))
            wallet_ids = [r[0] for r in cur.fetchall()]
            print(f"{len(wallet_ids):,} most-common wallets (90 days before {as_of:%Y-%m-%d %H:%M})", flush=True)
        else:
            cur.execute("""SELECT DISTINCT f.wallet_id FROM fills f JOIN markets m ON m.id = f.market_id
                           WHERE m.question ILIKE %s AND f.ts < %s""", (args.target, as_of))
            wallet_ids = [r[0] for r in cur.fetchall()]
            print(f"{len(wallet_ids):,} wallets traded the target markets before {as_of:%Y-%m-%d}", flush=True)
        if args.dry_run:
            wallet_ids = sorted(wallet_ids)[:args.dry_run]

        written = tier = 0
        for i in range(0, len(wallet_ids), BATCH):
            ids = wallet_ids[i:i + BATCH]
            cur.execute("""
                SELECT f.wallet_id, count(*) fills, sum(f.size * f.price) notional,
                       count(*) FILTER (WHERE NOT f.is_taker) maker_fills,
                       sum(f.size * f.price) FILTER (WHERE NOT f.is_taker) maker_notional,
                       count(*) FILTER (WHERE f.is_taker AND f.is_buy) taker_buys,
                       count(*) FILTER (WHERE f.is_buy) buys,
                       count(DISTINCT f.market_id) markets, count(DISTINCT (f.ts AT TIME ZONE 'UTC')::date) days,
                       min(f.ts) first_ts, max(f.ts) last_ts,
                       percentile_cont(0.5) WITHIN GROUP (ORDER BY f.size * f.price) p50_fill,
                       percentile_cont(0.9) WITHIN GROUP (ORDER BY f.size * f.price) p90_fill,
                       w.wallet
                FROM fills f JOIN wallets w ON w.id = f.wallet_id
                WHERE f.wallet_id = ANY(%s) AND f.ts < %s GROUP BY f.wallet_id, w.wallet""", (ids, as_of))
            cols = [d[0] for d in cur.description]
            fill_rows = {r[0]: dict(zip(cols, r)) for r in cur.fetchall()}
            cur.execute("""
                SELECT wallet_id, market_id, outcome_idx,
                       coalesce(sum(size) FILTER (WHERE is_buy), 0) buy_size,
                       coalesce(sum(size * price) FILTER (WHERE is_buy), 0) buy_cost,
                       coalesce(sum(size) FILTER (WHERE NOT is_buy), 0) sell_size,
                       coalesce(sum(size * price) FILTER (WHERE NOT is_buy), 0) sell_proceeds,
                       extract(epoch FROM min(ts) FILTER (WHERE is_buy)) first_buy, extract(epoch FROM max(ts)) last_ts
                FROM fills WHERE wallet_id = ANY(%s) AND ts < %s
                GROUP BY wallet_id, market_id, outcome_idx""", (ids, as_of))
            cols = [d[0] for d in cur.description]
            books = defaultdict(list)
            for r in cur.fetchall():
                b = dict(zip(cols, r))
                b["first_buy"] = float(b["first_buy"]) if b["first_buy"] is not None else None
                b["last_ts"] = float(b["last_ts"])
                books[b["wallet_id"]].append(b)

            rows = []
            for wid, fr in fill_rows.items():
                stats, prior, size_profile, sample = snapshot(fr, books[wid], markets, as_of_ts)
                tier += stats.get("resolved_markets", 0) >= MIN_RESOLVED_FOR_JEV
                rows.append((fr["wallet"], as_of, "finance", Json(stats), Json(prior), Json(size_profile),
                             Json(sample), state_hash(stats, prior, size_profile, sample)))
                if args.dry_run:
                    print(json.dumps({"wallet": fr["wallet"], "stats": stats, "prior": prior,
                                      "size_profile": size_profile, "sample_bets": sample[:3]}, indent=1, default=str))
            if args.dry_run:
                return
            execute_values(cur, """INSERT INTO wallet_snapshots (wallet, as_of, domain, stats, prior, size_profile,
                                                                 sample_bets, state_hash)
                                   VALUES %s ON CONFLICT (wallet, as_of) DO NOTHING""", rows)
            c.commit()
            written += len(rows)
            print(f"  {written:,}/{len(wallet_ids):,} snapshots  ({time.time()-t0:.0f}s)", flush=True)
    print(f"done: {written:,} snapshots, {tier:,} with >= {MIN_RESOLVED_FOR_JEV} resolved markets (Jev tier), "
          f"{(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
