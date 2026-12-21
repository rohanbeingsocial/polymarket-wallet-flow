"""Is the 1h edge real, or is it cheap tokens plus an unrealistic spread?

ret = (exit - entry - 2*half_spread) / cost divides by the entry price, so the same
absolute move is a +0.6% return on a $0.90 token and a +9% return on a $0.06 token. If
the 1h result is concentrated in cheap tokens it is an artifact of that division AND of
assuming a flat 0.005 half-spread, which is ~1% of a $0.90 token and ~8% of a $0.06 one.

Reports, per entry-price bucket: the percentage return the backtest uses, and the raw
per-share price move net of spread, which no division can inflate.

    python diag_buckets.py [--folds 2025-10-01,2026-07-01]
"""
import argparse
import statistics
from collections import defaultdict

import backtest
import compute_stats
import pit
import pm
import prices
import run_backtest as rb
import triggers as trig

BUCKETS = [(0.05, 0.15), (0.15, 0.35), (0.35, 0.65), (0.65, 0.85), (0.85, 0.95)]
HS = backtest.HALF_SPREAD
DELAY = 60
PLACEBO_S = 12 * 3600  # an hour of the same day the trade did not trigger


def clustered(pairs):
    """pairs = (condition_id, value). One observation per market, then mean and t."""
    by_market = defaultdict(list)
    for cid, v in pairs:
        by_market[cid].append(v)
    vals = [statistics.fmean(v) for v in by_market.values()]
    if len(vals) < 3:
        return None, None, len(vals)
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals)
    return mean, (mean / (sd / len(vals) ** 0.5) if sd > 0 else None), len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="2025-10-01,2026-07-01")
    ap.add_argument("--groups", default="jev_informed,everyone_classifiable")
    ap.add_argument("--min-hours-to-res", type=float, default=0.0,
                    help="drop trades whose market resolved within N hours (px_1h would be the payout)")
    args = ap.parse_args()
    cache = prices.PriceCache()
    markets = pm.read_json(pm.DATA_DIR / "markets.json.gz")

    for cutoff in [f for f in args.folds.split(",") if f]:
        states, verdicts = rb.fold_state(cutoff)
        gs = rb.groups(states, verdicts)
        wanted = set().union(*gs.values()) if gs else set()
        rows = trig.load(start_ts=pit.cutoff_ts(cutoff), min_notional=100.0, wallets=wanted)
        if args.min_hours_to_res:
            keep, gap = [], args.min_hours_to_res * 3600
            for r in rows:
                res = (markets.get(r["condition_id"]) or {}).get("resolved_at")
                ts_res = compute_stats.parse_time(res) if res else None
                if ts_res and ts_res - r["ts"] >= gap:
                    keep.append(r)
            print(f"fold {cutoff}: {len(keep):,}/{len(rows):,} triggers survive the "
                  f"{args.min_hours_to_res:g}h-to-resolution filter", flush=True)
            rows = keep
        snap = prices.Snapshot(cache, {(r["token_id"], r["ts"]) for r in rows},
                               (DELAY, 3600, PLACEBO_S, PLACEBO_S + 3600))
        by_wallet = defaultdict(list)
        for r in rows:
            by_wallet[r["wallet"]].append(r)

        for gname in args.groups.split(","):
            trigs = [r for w in gs.get(gname, []) for r in by_wallet.get(w, [])]
            trades, _ = backtest.simulate(trigs, snap, delay_s=DELAY, horizons={"1h": 3600})
            trades = [t for t in trades if t.get("px_1h") is not None]
            print(f"\n{'='*104}\nFOLD {cutoff}   {gname}   {len(trades):,} trades")
            print(f"{'entry band':>12} {'trades':>8} {'markets':>8} {'pct ret':>10} {'t':>7} "
                  f"{'per-share':>11} {'t':>7} {'gross move':>11} {'spread cost':>12}")
            for lo, hi in BUCKETS:
                sel = [t for t in trades if lo <= t["entry"] < hi]
                if not sel:
                    continue
                pct_m, pct_t, n = clustered([(t["condition_id"], t["ret_1h"]) for t in sel])
                # per-share dollars: the move itself, minus the two crossings, undivided
                abs_m, abs_t, _ = clustered([(t["condition_id"], t["px_1h"] - t["entry"] - 2 * HS)
                                             for t in sel])
                gross, _, _ = clustered([(t["condition_id"], t["px_1h"] - t["entry"]) for t in sel])
                med_entry = statistics.median(t["entry"] for t in sel)
                print(f"{lo:>5.2f}-{hi:<6.2f} {len(sel):>8,} {n:>8,} "
                      f"{pct_m:>+10.4f} {pct_t:>+7.1f} {abs_m:>+11.4f} {abs_t:>+7.1f} "
                      f"{gross:>+11.4f} {2*HS/med_entry:>11.1%}")
            pct_m, pct_t, n = clustered([(t["condition_id"], t["ret_1h"]) for t in trades])
            abs_m, abs_t, _ = clustered([(t["condition_id"], t["px_1h"] - t["entry"] - 2 * HS)
                                         for t in trades])
            print(f"{'ALL':>12} {len(trades):>8,} {n:>8,} {pct_m:>+10.4f} {pct_t:>+7.1f} "
                  f"{abs_m:>+11.4f} {abs_t:>+7.1f}")

            # PLACEBO: the same token and the same day, but an hour that the wallet's trade
            # did not start. If an arbitrary hour drifts up just as much, the trade carries
            # no information and the "edge" is the token drifting toward its own resolution.
            placebo = []
            for t in trades:
                a = snap.at(t["token_id"], t["ts"] + PLACEBO_S)
                b = snap.at(t["token_id"], t["ts"] + PLACEBO_S + 3600)
                if a is not None and b is not None:
                    placebo.append((t["condition_id"], b - a))
            real, real_t, _ = clustered([(t["condition_id"], t["px_1h"] - t["entry"]) for t in trades])
            pm_, pm_t, pn = clustered(placebo)
            print(f"{'PLACEBO':>12} {len(placebo):>8,} {pn:>8,} "
                  f"gross move real {real:>+.4f} (t{real_t:>+.1f})   "
                  f"placebo +{PLACEBO_S//3600}h {pm_:>+.4f} (t{pm_t:>+.1f})")
        del rows, by_wallet, snap


if __name__ == "__main__":
    main()
