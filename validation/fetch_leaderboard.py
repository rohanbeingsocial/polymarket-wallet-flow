"""Step 1: pull the top-N wallets for one category from the v2 leaderboard.

Takes both the PnL board and the volume board and unions them. The PnL board alone
is survivorship-biased (only winners); the volume board brings in market makers and
losers, which the classifier needs to see.

Usage: python fetch_leaderboard.py --category politics --top 1000
"""
import argparse

import pm


def fetch_board(category, time_period, sort_by, top):
    rows, _ = pm.walk("/v2/leaderboard",
                      {"category": category, "time_period": time_period, "sort_by": sort_by, "limit": min(top, 1000)},
                      max_rows=top)
    return rows


def fetch(category="politics", time_period="all", top=1000):
    """Union of the PnL and volume boards, saved to <data>/leaderboard_<category>_<period>.json."""
    wallets = {}
    for board in ("PNL", "VOLUME"):
        rows = fetch_board(category, time_period, board, top)
        print(f"{board}: {len(rows)} rows", flush=True)
        for row in rows:
            entry = wallets.setdefault(row["user_id"].lower(), {
                "wallet": row["user_id"].lower(), "user_name": row.get("user_name"),
                "x_username": row.get("x_username"), "verified": row.get("verified"),
                "pnl": row.get("pnl"), "volume_shares": row.get("volume"),
            })
            entry[f"rank_{board.lower()}"] = row.get("rank")
    if not wallets:
        raise RuntimeError(f"leaderboard returned no wallets for category={category!r}")
    out = pm.DATA_DIR / f"leaderboard_{category}_{time_period}.json"
    pm.write_json(out, {"category": category, "time_period": time_period, "wallets": list(wallets.values())})
    print(f"{len(wallets)} unique wallets -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="politics")
    ap.add_argument("--time-period", default="all", choices=["day", "week", "month", "all"])
    ap.add_argument("--top", type=int, default=1000)
    args = ap.parse_args()
    fetch(args.category, args.time_period, args.top)


if __name__ == "__main__":
    main()
