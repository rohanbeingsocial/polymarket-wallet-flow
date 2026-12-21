"""Turn one wallet's raw history into the small stats block Jev will read.

Code does all the math here; Jev only ever sees the finished numbers. Fills are
streamed in one pass, so a market maker with millions of fills fits in memory.

`markets` below is a markets.MarketCache (or any dict-like with .get(condition_id)
-> {"payouts", "resolved_at", "politics"}).

fetch_wallets.py calls wallet_stats() as each wallet finishes; triage.py calls
position_stats(). Standalone usage recomputes every finished wallet (needs the
network for market lookups) and rewrites <data>/stats_summary.csv:
    python compute_stats.py --board <data>/leaderboard_politics_all.json
"""
import argparse
import csv
import re
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pm

MIN_RESOLVED_MARKETS = 30  # below this, edge is too noisy to call skill
SAMPLE_BETS = 12
POSITION_STATUSES = ("CLOSED", "OPEN", "REDEEMABLE_LOST")
COLUMNS = ("wallet", "user_name", "rank_pnl", "rank_volume", "leaderboard_pnl", "fills", "maker_fill_share",
           "maker_notional_share", "resolved_markets", "resolved_bets", "win_rate", "avg_entry_price", "edge_per_bet",
           "edge_t_stat", "return_on_cost_if_held", "longshot_share", "favorite_share", "both_sides_share",
           "politics_share", "politics_resolved_markets", "politics_win_rate", "politics_edge_per_bet",
           "politics_edge_t_stat", "median_hold_hours", "realized_pnl_usdc", "notional_usdc", "avg_fill_usdc",
           "buy_share", "active_days", "markets_traded", "first_fill", "last_fill", "enough_sample")


def merge_positions(rows_by_status):
    """One position per outcome token across status queries (they overlap), tagged with the status queried."""
    seen, positions = set(), []
    for status in POSITION_STATUSES:
        for p in rows_by_status.get(status) or []:
            key = p.get("token_id") or (p.get("condition_id"), p.get("outcome_index"))
            if key not in seen:
                seen.add(key)
                positions.append({**p, "_from": status})
    return positions


def load_positions(wallet_dir):
    return merge_positions({s: pm.read_jsonl_gz(wallet_dir / f"positions_{s}.jsonl.gz") for s in POSITION_STATUSES})


def iter_fills(wallet_dir):
    return pm.read_jsonl_gz(wallet_dir / "fills.jsonl.gz")


def parse_time(value):
    """Epoch seconds from Gamma's timestamps ('2024-11-06T12:00:00Z', '2025-01-07 18:15:55+00')."""
    if not value:
        return None
    text = value.replace("Z", "+00:00")
    text = re.sub(r"([+-]\d\d)$", r"\1:00", text)
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def position_outcome(p, markets):
    """Final value (0..1) of the held outcome, or None while the market is unresolved.

    Gamma payouts first. Fallback for markets Gamma does not return: rows from the
    REDEEMABLE_LOST query lost, and REDEEMABLE rows from the OPEN query won.
    """
    idx = p.get("outcome_index")
    payouts = (markets.get(p.get("condition_id")) or {}).get("payouts")
    if payouts and idx is not None and 0 <= idx < len(payouts):
        return payouts[idx] / sum(payouts)
    if p.get("_from") == "REDEEMABLE_LOST":
        return 0.0
    if p.get("_from") == "OPEN" and p.get("status") == "REDEEMABLE":
        return 1.0
    return None


def resolved_bets(positions, markets):
    bets = []
    for p in positions:
        outcome, bought = position_outcome(p, markets), p.get("total_size") or 0
        price = p.get("avg_price")
        # Outcome tokens settle at 0 or 1, so an entry price outside that range is a bad row
        # (seen once in ~200k: a neg-risk position reporting avg_price 193471 at zero cost).
        if outcome is None or bought <= 0 or price is None or not 0 < price <= 1:
            continue
        bets.append({"condition_id": p["condition_id"], "market": p.get("title") or "", "outcome": p.get("outcome"),
                     "avg_price": p["avg_price"], "shares": bought, "cost_usdc": bought * p["avg_price"],
                     "outcome_value": outcome, "edge": outcome - p["avg_price"],
                     "politics": bool((markets.get(p["condition_id"]) or {}).get("politics")),
                     "last_event_at": p.get("last_event_at") or 0})
    return bets


def edge_stats(bets):
    if not bets:
        return {}
    edges = [b["edge"] for b in bets]
    cost = sum(b["cost_usdc"] for b in bets)
    mean_edge = statistics.fmean(edges)
    t_stat = None
    if len(edges) >= 3 and statistics.stdev(edges) > 0:
        t_stat = mean_edge / (statistics.stdev(edges) / len(edges) ** 0.5)
    prices = [b["avg_price"] for b in bets]
    return {
        "resolved_bets": len(bets),
        "resolved_markets": len({b["condition_id"] for b in bets}),
        "win_rate": sum(b["outcome_value"] >= 0.99 for b in bets) / len(bets),
        "avg_entry_price": statistics.fmean(prices),
        "edge_per_bet": mean_edge,
        "edge_t_stat": t_stat,
        "return_on_cost_if_held": sum(b["shares"] * b["edge"] for b in bets) / cost if cost else None,
        "longshot_share": sum(p < 0.15 for p in prices) / len(prices),
        "favorite_share": sum(p > 0.85 for p in prices) / len(prices),
    }


def both_sides_share(positions):
    sides = defaultdict(set)
    for p in positions:
        if p.get("condition_id") and p.get("outcome_index") is not None and (p.get("total_size") or 0) > 0:
            sides[p["condition_id"]].add(p["outcome_index"])
    return sum(len(s) >= 2 for s in sides.values()) / len(sides) if sides else None


def position_stats(positions, markets):
    """Everything computable from finished positions alone (no fills needed)."""
    bets = resolved_bets(positions, markets)
    politics = [b for b in bets if b["politics"]]
    political = edge_stats(politics)
    costs = [((p.get("total_size") or 0) * (p.get("avg_price") or 0),
              bool((markets.get(p.get("condition_id")) or {}).get("politics"))) for p in positions]
    total_cost = sum(c for c, _ in costs)
    stats = {
        **edge_stats(bets),
        "politics_share": sum(c for c, is_pol in costs if is_pol) / total_cost if total_cost else None,
        "politics_resolved_markets": political.get("resolved_markets", 0),
        "politics_win_rate": political.get("win_rate"),
        "politics_edge_per_bet": political.get("edge_per_bet"),
        "politics_edge_t_stat": political.get("edge_t_stat"),
        "realized_pnl_usdc": sum(p.get("realized_pnl") or 0 for p in positions),
        "both_sides_share": both_sides_share(positions),
        "positions": len(positions),
    }
    stats["enough_sample"] = stats.get("resolved_markets", 0) >= MIN_RESOLVED_MARKETS
    recent = sorted(bets, key=lambda b: b["last_event_at"], reverse=True)[:SAMPLE_BETS]
    sample = [{"market": b["market"], "bought": b["outcome"], "entry_price": round(b["avg_price"], 3),
               "cost_usdc": round(b["cost_usdc"], 2), "result": "won" if b["outcome_value"] >= 0.99 else "lost",
               "edge": round(b["edge"], 3), "politics": b["politics"]} for b in recent]
    return stats, sample


def fill_stats(fills):
    """One streaming pass: totals, maker share, activity, and per-token first buy / last sell."""
    count = buys = 0
    notional = maker_count = maker_notional = 0.0
    days, markets, first_buy, last_sell = set(), set(), {}, {}
    first_ts = last_ts = None
    for f in fills:
        value = (f.get("size") or 0) * (f.get("price") or 0)
        count += 1
        notional += value
        if f.get("maker"):
            maker_count += 1
            maker_notional += value
        markets.add(f.get("condition_id"))
        token, ts = f.get("token_id"), f.get("timestamp")
        if ts:
            days.add(ts // 86400)
            first_ts, last_ts = min(ts, first_ts or ts), max(ts, last_ts or ts)
        if f.get("side") == "BUY":
            buys += 1
            if token and ts:
                first_buy[token] = min(ts, first_buy.get(token, ts))
        elif token and ts:
            last_sell[token] = max(ts, last_sell.get(token, ts))
    if not count:
        return {"fills": 0}, first_buy, last_sell

    def day(ts):
        return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d") if ts else None

    return {
        "fills": count,
        "notional_usdc": notional,
        "avg_fill_usdc": notional / count,
        "buy_share": buys / count,
        "maker_fill_share": maker_count / count,
        "maker_notional_share": maker_notional / notional if notional else None,
        "active_days": len(days),
        "markets_traded": len(markets),
        "first_fill": day(first_ts),
        "last_fill": day(last_ts),
    }, first_buy, last_sell


def median_hold_hours(positions, first_buy, last_sell, markets):
    """First buy -> last sell (exited) or -> resolution (held), per outcome token."""
    status = {p.get("token_id"): (p.get("status"), p.get("condition_id")) for p in positions}
    holds = []
    for token, start in first_buy.items():
        pos_status, cid = status.get(token, (None, None))
        end = None
        if pos_status == "CLOSED" and token in last_sell:
            end = last_sell[token]
        else:
            end = parse_time((markets.get(cid) or {}).get("resolved_at"))
        if end and end > start:
            holds.append((end - start) / 3600)
    return statistics.median(holds) if holds else None


def wallet_ids(wallet_dir):
    ids = {p["condition_id"] for p in load_positions(wallet_dir) if p.get("condition_id")}
    ids.update(f["condition_id"] for f in iter_fills(wallet_dir) if f.get("condition_id"))
    return ids


def wallet_stats(wallet_dir, board_row, markets):
    positions = load_positions(wallet_dir)
    fills, first_buy, last_sell = fill_stats(iter_fills(wallet_dir))
    stats, sample = position_stats(positions, markets)
    stats = {**stats, "median_hold_hours": median_hold_hours(positions, first_buy, last_sell, markets), **fills}
    return {"wallet": wallet_dir.name, "leaderboard": board_row, "stats": stats, "sample_bets": sample}


def summary_row(result, columns=COLUMNS):
    board, stats = result["leaderboard"], result["stats"]
    row = {"wallet": result["wallet"], "user_name": board.get("user_name"), "rank_pnl": board.get("rank_pnl"),
           "rank_volume": board.get("rank_volume"), "leaderboard_pnl": board.get("pnl"), **stats}
    return [round(v, 4) if isinstance(v, float) else v for v in (row.get(c) for c in columns)]


def append_csv(rows, name="stats_summary.csv", columns=COLUMNS):
    path = pm.DATA_DIR / name
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow(columns)
        writer.writerows(rows)


def is_done(wallet_dir):
    state = wallet_dir / "state.json"
    return state.exists() and pm.read_json(state).get("done", False)


def repatch_positions(markets=None):
    """Recompute only the position-derived stats, reusing the stored fill stats.

    Streaming 40M fills again to fix position math costs ~100 min; positions alone take ~1 min.
    Uses the saved market cache, so it needs no network.
    """
    from markets import MarketCache

    markets = markets or MarketCache()
    stats_dir = pm.DATA_DIR / "stats"
    # Markets that were open (or missed) at download time may have resolved since: look them up once.
    unknown = set()
    for path in stats_dir.glob("*.json"):
        wallet = pm.read_json(path)["wallet"]
        unknown.update(p["condition_id"] for p in load_positions(pm.DATA_DIR / "wallets" / wallet)
                       if p.get("condition_id") and not markets.closed.get(p["condition_id"]))
    print(f"looking up {len(unknown)} markets not in the cache", flush=True)
    markets.ensure(unknown)
    markets.save()
    fill_only = ("fills", "notional_usdc", "avg_fill_usdc", "buy_share", "maker_fill_share", "maker_notional_share",
                 "active_days", "markets_traded", "first_fill", "last_fill", "median_hold_hours")
    (pm.DATA_DIR / "stats_summary.csv").unlink(missing_ok=True)
    rows = []
    for i, path in enumerate(sorted(stats_dir.glob("*.json")), 1):
        result = pm.read_json(path)
        positions = load_positions(pm.DATA_DIR / "wallets" / result["wallet"])
        fresh, sample = position_stats(positions, markets)
        kept = {k: result["stats"].get(k) for k in fill_only}
        result["stats"], result["sample_bets"] = {**fresh, **kept}, sample
        pm.write_json(path, result)
        rows.append(summary_row(result))
        if i % 200 == 0:
            print(f"[{i}] repatched", flush=True)
    append_csv(rows)
    print(f"repatched {len(rows)} wallets -> {pm.DATA_DIR / 'stats_summary.csv'}")


def recompute(board_path):
    """Recompute stats for every fully downloaded wallet (e.g. after a stats fix); needs the network."""
    from markets import MarketCache  # local import: only the recompute needs market lookups

    board = {w["wallet"]: w for w in pm.read_json(Path(board_path))["wallets"]}
    markets = MarketCache()
    wallets_dir = pm.DATA_DIR / "wallets"
    done = sorted(d for d in wallets_dir.iterdir() if d.is_dir() and is_done(d)) if wallets_dir.exists() else []
    (pm.DATA_DIR / "stats_summary.csv").unlink(missing_ok=True)
    rows = []
    for i, wallet_dir in enumerate(done, 1):
        markets.ensure(wallet_ids(wallet_dir))
        result = wallet_stats(wallet_dir, board.get(wallet_dir.name, {}), markets)
        pm.write_json(pm.DATA_DIR / "stats" / f"{wallet_dir.name}.json", result)
        rows.append(summary_row(result))
        markets.save(min_interval_s=300)
        print(f"[{i}/{len(done)}] {wallet_dir.name} resolved={result['stats'].get('resolved_markets')}", flush=True)
    markets.save()
    append_csv(rows)
    print(f"{len(rows)} wallets -> {pm.DATA_DIR / 'stats_summary.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True)
    recompute(ap.parse_args().board)


if __name__ == "__main__":
    main()
