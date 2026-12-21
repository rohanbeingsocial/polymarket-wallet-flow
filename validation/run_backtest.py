"""Run the out-of-sample paper trade for every fold and every control group.

Each fold classifies wallets from what was knowable at its cutoff (pit.py + classify.py)
and then trades only fills that happened after it. Groups are defined from that same
point-in-time state, so the code baseline gets exactly the same information Jev got.

    python run_backtest.py [--min-notional 100] [--folds 2025-10-01,...]
"""
import argparse
import csv
import json
import random
import statistics
from collections import defaultdict

import backtest
import pit
import pm
import prices
import triggers as trig

FOLDS = ("2025-10-01", "2026-01-01", "2026-04-01", "2026-07-01")
MIN_POLITICS_MARKETS = 30


def fold_state(cutoff):
    """Point-in-time stats plus Jev's verdict for every wallet classifiable at the cutoff."""
    states, verdicts = {}, {}
    for path in (pm.DATA_DIR / "pit" / cutoff).glob("*.json"):
        s = pm.read_json(path)
        if (s["stats"].get("politics_resolved_markets") or 0) >= MIN_POLITICS_MARKETS:
            states[s["wallet"]] = s["stats"]
    # classify.py --states pit/<cutoff> tags its output with that path
    for jev_dir in (pm.DATA_DIR / "jev" / "pit" / cutoff, pm.DATA_DIR / "jev" / cutoff):
        if jev_dir.exists():
            for path in jev_dir.glob("*.json"):
                v = pm.read_json(path)
                verdicts[v["wallet"]] = v
            break
    return states, verdicts


def groups(states, verdicts, seed=0):
    """Every wallet set we compare. Membership uses only pre-cutoff information.

    The code groups need no Jev, so the whole comparison runs (minus the jev_ rows)
    before any classification exists. That is deliberate: the code baseline is the
    control Jev has to beat, and it is worth having on its own.
    """
    def code(pred):
        return [w for w, s in states.items() if pred(s)]

    code_skilled = code(lambda s: (s.get("politics_edge_t_stat") or -9) >= 2
                        and (s.get("politics_edge_per_bet") or -9) >= 0.03)
    rng = random.Random(seed)
    out = {
        "code_skilled(t>=2,edge>=.03)": code_skilled,
        "code_t>=2": code(lambda s: (s.get("politics_edge_t_stat") or -9) >= 2),
        "code_edge>=.05": code(lambda s: (s.get("politics_edge_per_bet") or -9) >= 0.05),
        "code_fade(t<=-2)": code(lambda s: (s.get("politics_edge_t_stat") or 9) <= -2),
        "random_same_size": rng.sample(list(states), min(len(code_skilled), len(states))) if states else [],
        "everyone_classifiable": list(states),
    }
    if not verdicts:
        return out

    classified = [w for w in states if w in verdicts]

    def jev(pred):
        return [w for w in classified if pred(verdicts[w])]

    informed = jev(lambda v: v.get("jev_class") == "informed" and (v.get("worth_following") or 0) >= 0.5)
    skilled_set = set(code_skilled)
    out.update({
        "jev_informed": informed,
        "jev_worth_following>=0.5": jev(lambda v: (v.get("worth_following") or 0) >= 0.5),
        "jev_top_quartile": jev(lambda v: (v.get("worth_following") or 0) >= 0.75),
        "jev_informed AND code": [w for w in informed if w in skilled_set],
        "jev_informed NOT code": [w for w in informed if w not in skilled_set],
        "jev_noise_or_farmer": jev(lambda v: v.get("jev_class") in ("noise", "favorite_farmer")),
        "jev_market_maker": jev(lambda v: v.get("jev_class") == "market_maker"),
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-notional", type=float, default=100.0)
    ap.add_argument("--folds", default=",".join(FOLDS))
    ap.add_argument("--half-spread", type=float, default=backtest.HALF_SPREAD)
    ap.add_argument("--delay", type=int, default=backtest.DELAY_S,
                    help="seconds between the source fill and our entry (1-min price bars, so 60 is the floor)")
    ap.add_argument("--horizons", default=",".join(f"{k}={v}" for k, v in backtest.HORIZONS.items()),
                    help="exit horizons, e.g. 5m=300,1h=3600")
    ap.add_argument("--skip-fetch", action="store_true", help="assume the price cache is already warm")
    ap.add_argument("--workers", type=int, default=16, help="price-fetch threads")
    args = ap.parse_args()
    folds = [f for f in args.folds.split(",") if f]
    horizons = {p.split("=")[0]: int(p.split("=")[1]) for p in args.horizons.split(",") if p}

    cache = prices.PriceCache()
    all_rows, per_fold = [], {}

    # Folds are handled one at a time and the triggers re-read per pass: holding every
    # fold's rows at once cost more RAM than re-reading a 19 MB file costs time.
    def fold_plan(cutoff):
        states, verdicts = fold_state(cutoff)
        gs = groups(states, verdicts)
        wanted = set().union(*gs.values()) if gs else set()
        rows = trig.load(start_ts=pit.cutoff_ts(cutoff), min_notional=args.min_notional, wallets=wanted)
        for r in rows:  # the title is only ever printed, and it dominates the row size
            r["title"] = r["title"][:70]
        return states, verdicts, gs, rows

    if not args.skip_fetch:
        pairs = set()
        for cutoff in folds:
            _, _, _, rows = fold_plan(cutoff)
            pairs.update((r["token_id"], r["ts"]) for r in rows)
            print(f"fold {cutoff}: {len(rows):,} triggers >= ${args.min_notional:,.0f}", flush=True)
            del rows
        cache.ensure(sorted(pairs), workers=args.workers)
        del pairs

    for cutoff in folds:
        states, verdicts, gs, rows = fold_plan(cutoff)
        if not verdicts:
            print(f"fold {cutoff}: no Jev verdicts yet, running the code groups only", flush=True)
        # Resolve every price this fold needs once, before any group is simulated.
        offsets = (args.delay,) + tuple(horizons.values())
        snap = prices.Snapshot(cache, {(r["token_id"], r["ts"]) for r in rows}, offsets)
        by_wallet = defaultdict(list)
        for r in rows:
            by_wallet[r["wallet"]].append(r)
        print(f"\n{'='*118}\nFOLD {cutoff}\n{'='*118}", flush=True)
        fold_rows = []
        for name, wallets in gs.items():
            group_trigs = [r for w in wallets for r in by_wallet.get(w, [])]
            trades, drops = backtest.simulate(group_trigs, snap, delay_s=args.delay,
                                              half_spread=args.half_spread, horizons=horizons)
            row = backtest.summarize(trades, label=name, horizons=horizons)
            row.update({"fold": cutoff, "group_wallets": len(wallets), "drops": drops})
            fold_rows.append(row)
            all_rows.append(row)
        per_fold[cutoff] = fold_rows
        print(backtest.table(fold_rows, columns=("label", "trades", "markets", "mean_ret_per_market",
                                                 "t_stat_clustered", "boot_lo", "boot_hi",
                                                 "pnl_per_trade", "win_rate")), flush=True)
        # round trip at every horizon: what a copier who exits on the clock actually keeps
        exits = ("label", "trades", "median_slippage", "median_entry")
        for name in horizons:
            exits += (f"ret_{name}_mean", f"ret_{name}_t", f"mean_drift_{name}")
        print(backtest.table(fold_rows, columns=exits), flush=True)
        del rows, by_wallet, states, verdicts, gs, snap

    out = pm.DATA_DIR / f"backtest_results_d{args.delay}.json"
    pm.write_json(out, {"min_notional": args.min_notional, "half_spread": args.half_spread,
                        "delay_s": args.delay, "horizons": horizons,
                        "stake": backtest.STAKE, "rows": all_rows})
    print(f"\nwrote {out}")

    print(f"\n{'='*118}\nACROSS FOLDS (mean per-market return, clustered t)\n{'='*118}")
    names = list(dict.fromkeys(r["label"] for r in all_rows))
    header = f"{'group':>30} " + " ".join(f"{c:>20}" for c in per_fold)
    print(header)
    for name in names:
        cells = []
        for cutoff in per_fold:
            row = next((r for r in per_fold[cutoff] if r["label"] == name), None)
            if not row or not row.get("trades"):
                cells.append("—".rjust(20))
            else:
                m, t = row.get("mean_ret_per_market"), row.get("t_stat_clustered")
                cells.append((f"{m:+.3f} (t{t:+.1f})" if m is not None and t is not None else "—").rjust(20))
        print(f"{name:>30} " + " ".join(cells))


if __name__ == "__main__":
    main()
