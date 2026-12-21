"""Is the domain scan's signal broad, or a handful of whales? Re-cut from the cached tapes.

domain_scan.py found finance +0.0113/share (t+3.1) and politics +0.0020 (t+0.5) on the whole
taker tape. Before either number drives the domain choice, this asks four questions of the
same sample (same seed, same triggers):

  WHALES   drop the top 1% / top 10 wallets by sampled taker notional; does the move survive?
  SUBTOPIC finance split into Fed/rates markets vs the rest (stocks, CPI, earnings, ...).
  SIZE     $500-2k vs $2k-10k vs >$10k orders.
  WHO      politics, geopolitics, finance: orders by the 1,666 politics-leaderboard wallets vs
           everyone else. The earlier +0.012 came from leaderboard wallets only, a universe
           picked by all-time profit; if they drift and the rest does not, that was survivorship.

Plus the drift CURVE: signed move from the 60 s entry out to 4 h, with the +12 h placebo, for
the paper's charts. No network beyond one Gamma candidate listing per domain; tapes and
prices come from the domain_scan caches.

    python domain_robust.py [--markets 150]
writes <data>/domain_robust.json
"""
import argparse
import json
import random
from collections import Counter, defaultdict

import compute_stats
import domain_scan as ds
import pm
import prices

DOMAINS = ("finance", "geopolitics", "politics", "crypto")
CURVE_S = (300, 900, 1800, 3600, 7200, 14400)  # measured from the 60 s entry
FED_WORDS = ("fed", "fomc", "interest rate", "rate cut", "rate hike", "bps", "powell", "warsh")
FED_TAGS = {"fed", "fed-rates", "fomc", "global-rates", "economic-policy"}
SIZE_BANDS = ((500, 2000), (2000, 10000), (10000, float("inf")))


def is_fed(market):
    slugs = {(t.get("slug") or "").lower() for t in market.get("tags") or []}
    question = (market.get("question") or "").lower()
    return bool(slugs & FED_TAGS) or any(w in question for w in FED_WORDS)


def summary(pairs):
    mean, t, n = ds.clustered(pairs)
    return {"mean": mean, "t": t, "markets": n, "orders": len(pairs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    board = {w["wallet"].lower() for w in pm.read_json(pm.DATA_DIR / "leaderboard_politics_all.json")["wallets"]}

    sample, trig, notional = {}, {}, {}
    for name in DOMAINS:
        pool = ds.candidates(name)
        pick = random.Random(args.seed).sample(sorted(pool), min(args.markets, len(pool)))
        sample[name] = {cid: pool[cid] for cid in pick}
        trig[name], notional[name] = [], Counter()
        for cid, m in sample[name].items():
            path = pm.DATA_DIR / "domain_tapes" / f"{cid}.json.gz"
            if not path.exists():
                continue  # only what domain_scan already pulled; this script adds no tape calls
            orders, _ = ds.taker_orders(cid)
            for o in orders:
                notional[name][o["wallet"]] += o["notional"]
            trig[name] += [{**t, "fed": is_fed(m)} for t in
                           ds.triggers(cid, orders, compute_stats.parse_time(m["closedTime"]))]
        print(f"{name:12} {len(sample[name])} markets, {len(trig[name]):,} triggers", flush=True)

    offsets = {ds.DELAY_S, ds.PLACEBO_S} | {ds.DELAY_S + c for c in CURVE_S} | {ds.PLACEBO_S + c for c in CURVE_S}
    pairs = {(t["token_id"], t["ts"]) for ts in trig.values() for t in ts}
    cache = prices.PriceCache()
    cache.ensure(pairs)  # already covered by domain_scan: this only confirms
    snap = prices.Snapshot(cache, pairs, tuple(sorted(offsets)))

    def move(t, start, length):
        a, b = snap.at(t["token_id"], t["ts"] + start), snap.at(t["token_id"], t["ts"] + start + length)
        return None if a is None or b is None else t["sign"] * (b - a)

    report = {}
    for name in DOMAINS:
        ts = trig[name]
        ranked = [w for w, _ in notional[name].most_common()]
        top1 = set(ranked[:max(1, len(ranked) // 100)])
        top10 = set(ranked[:10])
        rows = [(t, move(t, ds.DELAY_S, ds.HOLD_S)) for t in ts]
        rows = [(t, m) for t, m in rows if m is not None]
        pick = lambda cond: summary([(t["condition_id"], m) for t, m in rows if cond(t)])
        by_wallet = Counter(t["wallet"] for t, _ in rows)
        r = {
            "all": pick(lambda t: True),
            "no_top1pct": pick(lambda t: t["wallet"] not in top1),
            "no_top10": pick(lambda t: t["wallet"] not in top10),
            "top1pct_only": pick(lambda t: t["wallet"] in top1),
            "leaderboard": pick(lambda t: t["wallet"] in board),
            "not_leaderboard": pick(lambda t: t["wallet"] not in board),
            "leaderboard_buys": pick(lambda t: t["wallet"] in board and t["side"] == "BUY"),
            "trigger_wallets": len(by_wallet),
            "top5_wallet_trigger_share": sum(n for _, n in by_wallet.most_common(5)) / max(1, len(rows)),
            "size": {f"{lo:g}-{hi:g}": pick(lambda t, lo=lo, hi=hi: lo <= t["notional"] < hi) for lo, hi in SIZE_BANDS},
        }
        if name == "finance":
            r["fed"] = pick(lambda t: t["fed"])
            r["not_fed"] = pick(lambda t: not t["fed"])
            r["fed_markets_sampled"] = sum(is_fed(m) for m in sample[name].values())
        curve = {}
        for c in CURVE_S:
            real = [(t["condition_id"], v) for t in ts if (v := move(t, ds.DELAY_S, c)) is not None]
            fake = [(t["condition_id"], v) for t in ts if (v := move(t, ds.PLACEBO_S, c)) is not None]
            curve[c] = {"real": summary(real), "placebo": summary(fake)}
        r["curve"] = curve
        report[name] = r

    pm.write_json(pm.DATA_DIR / "domain_robust.json", report)
    f = lambda s: "—" if s["mean"] is None else f"{s['mean']:+.4f} (t{s['t']:+.1f}, {s['markets']} mk)"
    for name in DOMAINS:
        r = report[name]
        print(f"\n{'='*90}\n{name.upper()}   {r['trigger_wallets']:,} trigger wallets, "
              f"top 5 place {r['top5_wallet_trigger_share']:.0%} of triggers")
        for key in ("all", "no_top1pct", "no_top10", "top1pct_only", "leaderboard", "not_leaderboard",
                    "leaderboard_buys", "fed", "not_fed"):
            if key in r:
                print(f"  {key:18} {f(r[key])}")
        for band, s in r["size"].items():
            print(f"  size {band:13} {f(s)}")
        print("  curve (min)       " + "  ".join(f"{c//60:>4}m {r['curve'][c]['real']['mean'] or 0:+.4f}/"
                                              f"{r['curve'][c]['placebo']['mean'] or 0:+.4f}" for c in CURVE_S))
    print(f"\n-> {pm.DATA_DIR / 'domain_robust.json'}")


if __name__ == "__main__":
    main()
