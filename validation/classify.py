"""Classify each wallet with Jev from its precomputed stats block.

Code does every number (see compute_stats.py); Jev only judges what kind of trader the
wallet is. All questions go in one request per wallet (speculative fan-out), and each
one states its condition literally, because jev-1.13 reads instructions at face value
and does not do arithmetic.

Output: <data>/jev/<wallet>.json and <data>/jev_summary.csv.
Resumable: wallets already classified are skipped.

Usage: TYPESAFE_API_KEY=... python classify.py [--limit N] [--workers 8]
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed

import jev
import pm

CLASSES = {
    "market_maker": "Quotes both sides to earn the spread. Holds both outcomes of the same market, "
                    "most fills are maker fills, and profit is tiny next to volume traded.",
    "informed": "Bets a view and is right more often than the price implied. Buys at prices well below "
                "what the outcome turned out to be worth, over many resolved markets.",
    "noise": "Trades without an edge. Wins and losses roughly cancel, or it loses slowly.",
    "favorite_farmer": "Buys near-certain outcomes at very high prices. Wins nearly every bet while "
                       "earning almost nothing per bet.",
    "longshot_gambler": "Buys cheap unlikely outcomes. Loses most bets, hoping for rare large payoffs.",
    "partisan": "Bets one political side regardless of price, and keeps buying that side even when it loses.",
    "insider_like": "Takes large positions shortly before a market resolves in its favour, with unusual accuracy.",
    "hedger_arbitrageur": "Holds offsetting positions to lock in differences rather than to express a view.",
}
QUESTIONS = {
    "wallet_class": jev.choice(
        "The state describes one prediction-market wallet: its trading statistics and a sample of its "
        "resolved bets. Which single description fits this wallet best?", CLASSES),
    "worth_following": jev.noul(
        "Do this wallet's bets look like they come from someone who knows something about the outcome, "
        "rather than from luck, gambling, or market making?",
        true_means="The sample bets show a view that was repeatedly right, and the statistics support it.",
        false_means="Any of: it provides liquidity, it gambles, it follows one side blindly, or its results "
                    "look like chance."),
    "automated": jev.noul(
        "Does this wallet trade like an automated program rather than a person?",
        true_means="Very many fills, very many markets, short holding time, mechanical and repetitive behaviour.",
        false_means="A number of positions a person could plausibly manage by hand."),
    "partisan": jev.noul(
        "Do the sample bets show this wallet repeatedly backing one political side or one recurring theme?",
        true_means="The bets it bought are mostly for the same party, candidate, or cause.",
        false_means="The bets span different sides, themes, or non-political markets."),
}
COLUMNS = ("wallet", "user_name", "jev_class", "class_probability", "confidence", "worth_following", "automated",
           "partisan", "resolved_markets", "politics_resolved_markets", "politics_edge_per_bet",
           "politics_edge_t_stat", "win_rate", "avg_entry_price", "maker_fill_share", "both_sides_share",
           "median_hold_hours", "fills", "realized_pnl_usdc")
STATE_STATS = ("fills", "maker_fill_share", "both_sides_share", "markets_traded", "resolved_markets",
               "politics_resolved_markets", "win_rate", "avg_entry_price", "edge_per_bet", "edge_t_stat",
               "politics_edge_per_bet", "politics_win_rate", "longshot_share", "favorite_share",
               "median_hold_hours", "avg_fill_usdc", "notional_usdc", "realized_pnl_usdc", "politics_share",
               "active_days", "first_fill", "last_fill")


def build_state(result):
    """The small, precomputed state Jev sees: no raw history, no arithmetic left to do."""
    stats = result["stats"]
    numbers = {k: round(stats[k], 4) if isinstance(stats.get(k), float) else stats.get(k) for k in STATE_STATS}
    return {
        "what_this_is": "One Polymarket wallet. 'edge_per_bet' is the average of (final outcome value minus the "
                        "price it paid) over resolved bets: positive means it bought below fair value. "
                        "'edge_t_stat' above 2 means that edge is unlikely to be luck. Outcomes settle at 1 "
                        "(happened) or 0 (did not).",
        "statistics": numbers,
        "recent_resolved_bets": result.get("sample_bets", []),
    }


def classify(result):
    answers = jev.ask(build_state(result), QUESTIONS)["answers"]
    pick = answers["wallet_class"]
    return {
        "wallet": result["wallet"],
        "jev_class": pick.get("choice"),
        "class_probability": (pick.get("probabilities") or {}).get(pick.get("choice")),
        "confidence": pick.get("confidence"),
        "worth_following": answers["worth_following"].get("noul"),
        "automated": answers["automated"].get("noul"),
        "partisan": answers["partisan"].get("noul"),
        "raw": answers,
    }


def summary_row(verdict, result):
    stats, board = result["stats"], result["leaderboard"]
    row = {**verdict, "user_name": board.get("user_name"), **{k: stats.get(k) for k in COLUMNS if k in stats}}
    return [round(v, 4) if isinstance(v, float) else v for v in (row.get(c) for c in COLUMNS)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-politics-markets", type=int, default=30, help="skip wallets with a thin sample")
    ap.add_argument("--states", default="stats", help="state dir under <data> (e.g. pit/2026-01-01)")
    args = ap.parse_args()

    # A backtest fold classifies point-in-time states, so its verdicts live beside them.
    tag = args.states.replace("stats", "").strip("/")
    out_dir = pm.DATA_DIR / "jev" / tag if tag else pm.DATA_DIR / "jev"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for path in sorted((pm.DATA_DIR / args.states).glob("*.json")):
        result = pm.read_json(path)
        if (result["stats"].get("politics_resolved_markets") or 0) >= args.min_politics_markets:
            results.append(result)
    todo = [r for r in results if not (out_dir / f"{r['wallet']}.json").exists()][:args.limit or None]
    print(f"{len(results)} wallets with enough politics history; {len(todo)} to classify", flush=True)

    rows, tokens = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(classify, r): r for r in todo}
        for i, future in enumerate(as_completed(futures), 1):
            result = futures[future]
            try:
                verdict = future.result()
            except jev.JevError as err:
                print(f"FAIL {result['wallet']}: {err}", flush=True)
                continue
            pm.write_json(out_dir / f"{verdict['wallet']}.json", verdict)
            rows.append(summary_row(verdict, result))
            if i % 25 == 0:
                print(f"[{i}/{len(todo)}] {verdict['jev_class']} p={verdict['class_probability']}", flush=True)

    path = pm.DATA_DIR / (f"jev_summary_{tag.replace('/', '_')}.csv" if tag else "jev_summary.csv")
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow(COLUMNS)
        writer.writerows(rows)
    print(f"classified {len(rows)} wallets -> {path}")


if __name__ == "__main__":
    main()
