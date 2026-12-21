"""Point-in-time wallet state: what was knowable on date T, and nothing after it.

compute_stats.py works from /v2/positions, whose avg_price, total_size and realized_pnl
are CURRENT aggregates. A position opened before T and added to after T reports one
blended entry price, so those rows leak the future and cannot be used for a backtest.

So this module ignores positions entirely and replays the raw fill tape instead:
every fill strictly before T is folded into a per-token book, and a bet only counts
once its market had already resolved before T. The output matches the shape
compute_stats.position_stats returns, so classify.build_state works unchanged.

    python pit.py --cutoff 2026-04-01 [--limit N]
writes <data>/pit/<cutoff>/<wallet>.json
"""
import argparse
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import compute_stats
import pm

SAMPLE_BETS = compute_stats.SAMPLE_BETS
MIN_RESOLVED_MARKETS = compute_stats.MIN_RESOLVED_MARKETS


def cutoff_ts(text):
    """'2026-04-01' -> epoch seconds at UTC midnight."""
    return datetime.fromisoformat(text + "T00:00:00+00:00").timestamp()


def replay(wallet_dir, cutoff, markets):
    """Fold every fill before `cutoff` into a per-token book. One streaming pass."""
    books, days, condition_ids = {}, set(), set()
    count = buys = maker_count = 0
    notional = maker_notional = 0.0
    first_ts = last_ts = None
    for f in compute_stats.iter_fills(wallet_dir):
        ts, token = f.get("timestamp"), f.get("token_id")
        if not ts or ts >= cutoff or not token:
            continue
        size, price = f.get("size") or 0, f.get("price") or 0
        value = size * price
        count += 1
        notional += value
        if f.get("maker"):
            maker_count += 1
            maker_notional += value
        days.add(ts // 86400)
        condition_ids.add(f.get("condition_id"))
        first_ts, last_ts = min(ts, first_ts or ts), max(ts, last_ts or ts)
        book = books.get(token)
        if book is None:
            book = books[token] = {"condition_id": f.get("condition_id"), "title": f.get("title") or "",
                                   "outcome": f.get("outcome"), "outcome_index": f.get("outcome_index"),
                                   "buy_size": 0.0, "buy_cost": 0.0, "sell_size": 0.0, "sell_proceeds": 0.0,
                                   "first_buy": None, "last_ts": ts}
        book["last_ts"] = max(book["last_ts"], ts)
        if f.get("side") == "BUY":
            buys += 1
            book["buy_size"] += size
            book["buy_cost"] += value
            book["first_buy"] = min(ts, book["first_buy"] or ts)
        else:
            book["sell_size"] += size
            book["sell_proceeds"] += value

    def day(ts):
        return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d") if ts else None

    fills = {"fills": count, "notional_usdc": notional, "avg_fill_usdc": notional / count if count else None,
             "buy_share": buys / count if count else None,
             "maker_fill_share": maker_count / count if count else None,
             "maker_notional_share": maker_notional / notional if notional else None,
             "active_days": len(days), "markets_traded": len(condition_ids),
             "first_fill": day(first_ts), "last_fill": day(last_ts)}
    return books, fills


def outcome_index(book, market):
    """Which payout slot this token holds.

    /v2/trades reports outcome_index wrong for ~0.1% of tokens, which flips a loss into a
    win, so the label ("Yes"/"No"/a candidate name) is matched against Gamma's outcomes
    list first. The reported index is only a fallback for markets Gamma has no labels for.
    """
    labels, label = market.get("outcomes"), book.get("outcome")
    if labels and label is not None:
        hits = [i for i, name in enumerate(labels) if name == label]
        if len(hits) == 1:  # an ambiguous label is worse than no answer
            return hits[0]
    return book.get("outcome_index")


def bets_before(books, cutoff, markets, mismatches=None):
    """One bet per outcome token whose market had already resolved before the cutoff."""
    bets = []
    for token, b in books.items():
        market = markets.get(b["condition_id"]) or {}
        payouts, resolved = market.get("payouts"), compute_stats.parse_time(market.get("resolved_at"))
        idx = outcome_index(b, market)
        if mismatches is not None and idx is not None and idx != b.get("outcome_index"):
            mismatches.append((b["condition_id"], b.get("title"), b.get("outcome"), b.get("outcome_index"), idx))
        if not payouts or resolved is None or resolved >= cutoff:
            continue  # unresolved, or resolved after T: the answer was not known yet
        if idx is None or not 0 <= idx < len(payouts) or not sum(payouts):
            continue
        size = b["buy_size"]
        price = b["buy_cost"] / size if size > 0 else None
        # Outcome tokens settle at 0 or 1; anything outside that is a corrupt row (see compute_stats).
        if not size > 0 or price is None or not 0 < price <= 1:
            continue
        outcome = payouts[idx] / sum(payouts)
        held = max(0.0, size - b["sell_size"])
        bets.append({"condition_id": b["condition_id"], "market": b["title"], "outcome": b["outcome"],
                     "avg_price": price, "shares": size, "cost_usdc": b["buy_cost"],
                     "outcome_value": outcome, "edge": outcome - price,
                     "politics": bool(market.get("politics")),
                     "pnl_usdc": b["sell_proceeds"] + outcome * held - b["buy_cost"],
                     "hold_hours": (resolved - b["first_buy"]) / 3600 if b["first_buy"] else None,
                     "last_event_at": b["last_ts"]})
    return bets


def both_sides_share(books):
    sides = defaultdict(set)
    for b in books.values():
        if b["condition_id"] and b["outcome_index"] is not None and b["buy_size"] > 0:
            sides[b["condition_id"]].add(b["outcome_index"])
    return sum(len(s) >= 2 for s in sides.values()) / len(sides) if sides else None


def wallet_state(wallet_dir, board_row, cutoff, markets):
    """The same {wallet, leaderboard, stats, sample_bets} shape compute_stats produces."""
    books, fills = replay(wallet_dir, cutoff, markets)
    bets = bets_before(books, cutoff, markets)
    politics = [b for b in bets if b["politics"]]
    political = compute_stats.edge_stats(politics)
    total_cost = sum(b["buy_cost"] for b in books.values())
    politics_cost = sum(b["buy_cost"] for b in books.values()
                        if (markets.get(b["condition_id"]) or {}).get("politics"))
    holds = [b["hold_hours"] for b in bets if b["hold_hours"] is not None]
    stats = {
        **compute_stats.edge_stats(bets),
        "politics_share": politics_cost / total_cost if total_cost else None,
        "politics_resolved_markets": political.get("resolved_markets", 0),
        "politics_win_rate": political.get("win_rate"),
        "politics_edge_per_bet": political.get("edge_per_bet"),
        "politics_edge_t_stat": political.get("edge_t_stat"),
        "realized_pnl_usdc": sum(b["pnl_usdc"] for b in bets),
        "both_sides_share": both_sides_share(books),
        "positions": len(books),
        "median_hold_hours": statistics.median(holds) if holds else None,
        **fills,
    }
    stats["enough_sample"] = stats.get("resolved_markets", 0) >= MIN_RESOLVED_MARKETS
    recent = sorted(bets, key=lambda b: b["last_event_at"], reverse=True)[:SAMPLE_BETS]
    sample = [{"market": b["market"], "bought": b["outcome"], "entry_price": round(b["avg_price"], 3),
               "cost_usdc": round(b["cost_usdc"], 2), "result": "won" if b["outcome_value"] >= 0.99 else "lost",
               "edge": round(b["edge"], 3), "politics": b["politics"]} for b in recent]
    return {"wallet": wallet_dir.name, "cutoff": cutoff, "leaderboard": board_row,
            "stats": stats, "sample_bets": sample}


def run(cutoff_date, wallets=None, workers=6, limit=0, markets=None):
    cutoff = cutoff_ts(cutoff_date)
    if markets is None:  # callers doing several cutoffs pass it once; the cache is large
        markets = pm.read_json(pm.DATA_DIR / "markets.json.gz")
    board = {}
    for path in (pm.DATA_DIR).glob("leaderboard_*.json"):
        for row in pm.read_json(path)["wallets"]:
            board.setdefault(row["wallet"], row)
    out_dir = pm.DATA_DIR / "pit" / cutoff_date
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = [pm.DATA_DIR / "wallets" / w for w in wallets] if wallets else \
        sorted(p for p in (pm.DATA_DIR / "wallets").iterdir() if compute_stats.is_done(p))
    todo = [p for p in todo if not (out_dir / f"{p.name}.json").exists()][:limit or None]
    print(f"cutoff {cutoff_date}: {len(todo)} wallets to rebuild", flush=True)

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(wallet_state, p, board.get(p.name, {}), cutoff, markets): p for p in todo}
        for future in as_completed(futures):
            path = futures[future]
            try:
                state = future.result()
            except Exception as err:
                print(f"FAIL {path.name}: {err!r}", flush=True)
                continue
            pm.write_json(out_dir / f"{path.name}.json", state)
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(todo)}", flush=True)
    print(f"wrote {done} point-in-time states -> {out_dir}", flush=True)
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True, help="YYYY-MM-DD")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run(args.cutoff, workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
