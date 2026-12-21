"""Which domain should the wallet table be built on? Measured, not assumed, and without Jev.

Every criterion that decides the domain is arithmetic on tapes and prices, so this spends
zero Jev tokens. Per domain it reports three things:

  LIVE   (Gamma, open markets now): 24h volume, liquid market count, quoted spread, taker fee
         rate, and how much of the volume sits in short-dated markets (<3 days to close),
         where a one-hour drift test does not apply.
  WALLETS (taker tape of a random sample of recently resolved markets): how much taker
         notional comes from wallets seen in 2+ sampled markets. The table can only say
         something about a wallet it has seen before, so a domain of one-market tourists
         gives the table nothing to look up.
  SIGNAL (same sample): signed 1h price move after a large taker order, entered 60 s later,
         trades >= 48 h from resolution only, one observation per market, with the +12 h
         placebo on the same token. Net = gross minus quoted spread minus two taker fees.

Taker fees are per category and charged on BOTH crossings of a round trip:
fee per share = rate * p * (1 - p)  (docs.polymarket.com/trading/fees), so a politics
round trip at p = 0.5 costs 2 cents in fees before any spread.

    python domain_scan.py [--markets 50] [--domains politics,geopolitics,...]
writes <data>/domain_scan.json
"""
import argparse
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import compute_stats
import markets as mk
import pm
import prices

# First match wins: a geopolitics market usually carries the "politics" tag as well, and
# fee categories follow the same split (geopolitics is fee-free, politics is not).
DOMAINS = (
    ("sports", ("sports", "esports")),
    ("crypto", ("crypto",)),
    ("weather", ("weather",)),
    ("finance", ("economy", "finance", "fed", "economic-policy", "stocks", "business")),
    ("geopolitics", ("geopolitics",)),
    ("politics", ("politics", "elections")),
    ("culture", ("pop-culture", "culture", "awards", "tech", "ai", "tweets-markets", "mentions")),
)
# Gamma tag ids used to pull resolved candidates per domain (read off the live tag list).
TAG_IDS = {"sports": (1, 64), "crypto": (21,), "weather": (84,), "finance": (100328, 120, 159),
           "geopolitics": (100265,), "politics": (2, 144), "culture": (596, 18, 972)}

RESOLVED_FROM, RESOLVED_TO = "2026-03-25", "2026-09-20"
MIN_VOLUME = 20000  # lifetime $ volume for a sampled market
MIN_LIFE_S = 3 * 86400  # a market that lives < 3 days has no trade >= 48 h from resolution
TAPE_CAP = 30000  # taker fills per market; the tape comes newest first
TRIGGER_USD = 500.0
MAX_TRIGGERS_PER_MARKET = 40
DELAY_S, HOLD_S, PLACEBO_S = 60, 3600, 12 * 3600
MIN_HOURS_TO_RES = 48
BAND = (0.05, 0.95)
LIQUID_USD = 10000  # 24h volume for a market to count as liquid


def domain_of(market):
    slugs = {(t.get("slug") or "").lower() for t in market.get("tags") or []}
    for name, wanted in DOMAINS:
        if slugs.intersection(wanted):
            return name
    return "other"


def fee_rate(market):
    if not market.get("feesEnabled"):
        return 0.0
    schedule = market.get("feeSchedule") or {}
    return float(schedule.get("rate") or 0.0)


def clustered(pairs):
    """pairs = (condition_id, value). One observation per market -> (mean, t, markets)."""
    by_market = defaultdict(list)
    for cid, v in pairs:
        by_market[cid].append(v)
    vals = [statistics.fmean(v) for v in by_market.values()]
    if len(vals) < 3:
        return None, None, len(vals)
    mean, sd = statistics.fmean(vals), statistics.stdev(vals)
    return mean, (mean / (sd / len(vals) ** 0.5) if sd > 0 else None), len(vals)


# ---------------------------------------------------------------- LIVE

def live_snapshot():
    def page(offset):
        return mk.gamma_get("/markets", {"closed": "false", "active": "true", "limit": 100, "offset": offset,
                                         "include_tag": "true", "order": "volume24hr", "ascending": "false"})
    with ThreadPoolExecutor(max_workers=6) as ex:  # Gamma rejects offsets past ~2000
        rows = [m for p in ex.map(page, range(0, 2000, 100)) for m in p]
    now = time.time()
    by_domain = defaultdict(list)
    for m in rows:
        by_domain[domain_of(m)].append(m)
    total = sum(float(m.get("volume24hr") or 0) for m in rows)
    out = {}
    for name, ms in by_domain.items():
        vol = [float(m.get("volume24hr") or 0) for m in ms]
        liquid = []
        for m, v in zip(ms, vol):
            bid, ask = m.get("bestBid"), m.get("bestAsk")
            if v < LIQUID_USD or bid is None or ask is None:
                continue
            mid = (float(bid) + float(ask)) / 2
            if BAND[0] <= mid <= BAND[1]:  # tick-floor spreads on 0.001 tokens say nothing
                liquid.append((float(ask) - float(bid), v, fee_rate(m), mid))
        end = [compute_stats.parse_time(m.get("endDate")) for m in ms]
        short = sum(v for v, e in zip(vol, end) if e and e - now < 3 * 86400)
        wv = sum(x[1] for x in liquid) or 1
        out[name] = {
            "markets": len(ms), "vol24h": sum(vol), "vol_share": sum(vol) / total if total else 0,
            "liquid_markets": len(liquid),
            "spread_median": statistics.median(x[0] for x in liquid) if liquid else None,
            "spread_volw": sum(x[0] * x[1] for x in liquid) / wv if liquid else None,
            "fee_rate_volw": sum(x[2] * x[1] for x in liquid) / wv if liquid else None,
            # fee per share for one crossing at the liquid markets' volume-weighted mid
            "fee_per_cross_volw": sum(x[2] * x[3] * (1 - x[3]) * x[1] for x in liquid) / wv if liquid else None,
            "short_dated_share": short / sum(vol) if sum(vol) else 0,
        }
    return out


# ---------------------------------------------------------------- SAMPLE

def candidates(name):
    lo, hi = compute_stats.parse_time(RESOLVED_FROM + "T00:00:00Z"), compute_stats.parse_time(RESOLVED_TO + "T00:00:00Z")
    found = {}
    for tag in TAG_IDS[name]:
        for offset in range(0, 2000, 100):
            page = mk.gamma_get("/markets", {"closed": "true", "tag_id": tag, "limit": 100, "offset": offset,
                                             "volume_num_min": MIN_VOLUME, "end_date_min": "2026-03-01T00:00:00Z",
                                             "include_tag": "true"})
            for m in page:
                closed = compute_stats.parse_time(m.get("closedTime"))
                start = compute_stats.parse_time(m.get("startDate") or m.get("createdAt"))
                if (m.get("conditionId") and domain_of(m) == name and closed and start and lo <= closed <= hi
                        and closed - start >= MIN_LIFE_S):
                    found[m["conditionId"]] = m
            if len(page) < 100:
                break
    return found


def taker_orders(condition_id):
    """Taker fills on one market, merged per (tx, wallet, token, side) into one order each.

    Cached under <data>/domain_tapes so a larger or re-cut run never re-pulls a tape.
    """
    path = pm.DATA_DIR / "domain_tapes" / f"{condition_id}.json.gz"
    if path.exists():
        cached = pm.read_json(path)
        return cached["orders"], cached["capped"]
    orders, capped = _pull_orders(condition_id)
    pm.write_json(path, {"orders": orders, "capped": capped})
    return orders, capped


def _pull_orders(condition_id):
    orders, fills = {}, 0
    params = {"condition_id": condition_id, "limit": 1000, "taker_only": "true"}
    for rows, cursor in pm.pages("/v2/trades", params):
        for r in rows:
            size, price = r.get("size") or 0, r.get("price") or 0
            if size <= 0 or not 0 < price < 1 or not r.get("proxy_wallet"):
                continue
            key = (r.get("transaction_hash"), r["proxy_wallet"].lower(), r.get("token_id"), r.get("side"))
            o = orders.setdefault(key, {"wallet": key[1], "token_id": key[2], "side": key[3],
                                        "ts": r.get("timestamp"), "size": 0.0, "notional": 0.0})
            o["size"] += size
            o["notional"] += size * price
        fills += len(rows)
        if fills >= TAPE_CAP and cursor:
            return list(orders.values()), True
    return list(orders.values()), False


def triggers(condition_id, orders, resolved_ts):
    """Large taker orders far from resolution, the largest one per market-hour."""
    best = {}
    for o in orders:
        if o["notional"] < TRIGGER_USD or not o["ts"] or resolved_ts - o["ts"] < MIN_HOURS_TO_RES * 3600:
            continue
        vwap = o["notional"] / o["size"]
        if not BAND[0] <= vwap <= BAND[1]:
            continue
        hour = o["ts"] // 3600
        if hour not in best or o["notional"] > best[hour]["notional"]:
            best[hour] = {**o, "condition_id": condition_id, "sign": 1 if o["side"] == "BUY" else -1}
    return sorted(best.values(), key=lambda t: -t["notional"])[:MAX_TRIGGERS_PER_MARKET]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", type=int, default=50, help="resolved markets sampled per domain")
    ap.add_argument("--domains", default=",".join(TAG_IDS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    names = [d for d in args.domains.split(",") if d]
    t0 = time.time()

    live = live_snapshot()
    print(f"live snapshot: {sum(v['markets'] for v in live.values()):,} open markets "
          f"({time.time()-t0:.0f}s)", flush=True)

    sample = {}
    for name in names:
        pool = candidates(name)
        pick = random.Random(args.seed).sample(sorted(pool), min(args.markets, len(pool)))
        sample[name] = {cid: pool[cid] for cid in pick}
        print(f"{name:12} {len(pool):>5,} resolved candidates -> {len(pick)} sampled", flush=True)

    tapes = {}
    jobs = [(name, cid) for name in names for cid in sample[name]]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(taker_orders, cid): (name, cid) for name, cid in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            name, cid = futures[fut]
            try:
                tapes[cid] = fut.result()
            except Exception as err:
                print(f"  FAIL {cid[:14]}: {err!r}"[:110], flush=True)
            if i % 50 == 0:
                print(f"  tapes {i}/{len(jobs)}  {(time.time()-t0)/60:.1f} min", flush=True)

    trig = defaultdict(list)
    for name in names:
        for cid, m in sample[name].items():
            if cid in tapes:
                trig[name] += triggers(cid, tapes[cid][0], compute_stats.parse_time(m["closedTime"]))
    cache = prices.PriceCache()
    cache.ensure([(t["token_id"], t["ts"]) for ts in trig.values() for t in ts])
    offsets = (DELAY_S, HOLD_S, PLACEBO_S, PLACEBO_S + HOLD_S)
    snap = prices.Snapshot(cache, {(t["token_id"], t["ts"]) for ts in trig.values() for t in ts}, offsets)

    report = {}
    for name in names:
        # WALLETS: notional share from wallets that traded 2+ of the sampled markets
        seen_in = defaultdict(set)
        notional = Counter()
        orders_n = capped = 0
        for cid in sample[name]:
            if cid not in tapes:
                continue
            orders, cut = tapes[cid]
            capped += cut
            orders_n += len(orders)
            for o in orders:
                seen_in[o["wallet"]].add(cid)
                notional[o["wallet"]] += o["notional"]
        total_usd = sum(notional.values()) or 1
        repeat = {w for w, s in seen_in.items() if len(s) >= 2}
        top = sorted(notional.values(), reverse=True)

        # SIGNAL
        rate = statistics.median([fee_rate(m) for m in sample[name].values()] or [0])
        spread = (live.get(name) or {}).get("spread_median") or 0.01
        gross, net, placebo, by_side = [], [], [], defaultdict(list)
        for t in trig[name]:
            e, x = snap.at(t["token_id"], t["ts"] + DELAY_S), snap.at(t["token_id"], t["ts"] + HOLD_S)
            if e is None or x is None:
                continue
            move = t["sign"] * (x - e)
            gross.append((t["condition_id"], move))
            by_side[t["side"]].append((t["condition_id"], move))
            net.append((t["condition_id"], move - spread - 2 * rate * e * (1 - e)))
            a, b = snap.at(t["token_id"], t["ts"] + PLACEBO_S), snap.at(t["token_id"], t["ts"] + PLACEBO_S + HOLD_S)
            if a is not None and b is not None:
                placebo.append((t["condition_id"], t["sign"] * (b - a)))
        g, gt, gn = clustered(gross)
        n_, nt, _ = clustered(net)
        p_, pt, _ = clustered(placebo)
        b_, bt, bn = clustered(by_side["BUY"])
        s_, st, sn = clustered(by_side["SELL"])
        report[name] = {
            "buy_1h": b_, "buy_t": bt, "buy_markets": bn, "sell_1h": s_, "sell_t": st, "sell_markets": sn,
            "live": live.get(name), "sampled": len(sample[name]), "tapes_capped": capped,
            "taker_orders": orders_n, "taker_wallets": len(seen_in),
            "repeat_wallet_share": len(repeat) / max(1, len(seen_in)),
            "repeat_notional_share": sum(notional[w] for w in repeat) / total_usd,
            "top1pct_notional_share": sum(top[:max(1, len(top) // 100)]) / total_usd,
            "fee_rate": rate, "triggers": len(gross), "trigger_markets": gn,
            "gross_1h": g, "gross_t": gt, "net_1h": n_, "net_t": nt, "placebo_1h": p_, "placebo_t": pt,
        }

    pm.write_json(pm.DATA_DIR / "domain_scan.json", report)
    fmt = lambda v, f: "—" if v is None else format(v, f)
    print(f"\n{'='*112}\nLIVE (open markets now, top 2000 by 24h volume)")
    print(f"{'domain':12} {'mkts':>5} {'vol24h $':>12} {'share':>6} {'liquid':>6} {'spread med':>10} "
          f"{'spread vw':>9} {'fee rate':>8} {'fee/cross':>9} {'short-dated':>11}")
    for name, v in sorted(live.items(), key=lambda kv: -kv[1]["vol24h"]):
        print(f"{name:12} {v['markets']:>5} {v['vol24h']:>12,.0f} {v['vol_share']:>6.0%} {v['liquid_markets']:>6} "
              f"{fmt(v['spread_median'], '.4f'):>10} {fmt(v['spread_volw'], '.4f'):>9} "
              f"{fmt(v['fee_rate_volw'], '.3f'):>8} {fmt(v['fee_per_cross_volw'], '.4f'):>9} "
              f"{v['short_dated_share']:>11.0%}")
    print(f"\nWALLETS + SIGNAL (resolved {RESOLVED_FROM}..{RESOLVED_TO}, taker tape, >= {MIN_HOURS_TO_RES}h to resolution)")
    print(f"{'domain':12} {'mkts':>4} {'wallets':>8} {'repeat w':>8} {'repeat $':>8} {'top1% $':>7} "
          f"{'trig':>5} {'mk':>3} {'gross 1h':>9} {'t':>5} {'net 1h':>8} {'t':>5} {'placebo':>8} {'t':>5}")
    for name in names:
        r = report[name]
        print(f"{name:12} {r['sampled']:>4} {r['taker_wallets']:>8,} {r['repeat_wallet_share']:>8.0%} "
              f"{r['repeat_notional_share']:>8.0%} {r['top1pct_notional_share']:>7.0%} {r['triggers']:>5} "
              f"{r['trigger_markets']:>3} {fmt(r['gross_1h'], '+.4f'):>9} {fmt(r['gross_t'], '+.1f'):>5} "
              f"{fmt(r['net_1h'], '+.4f'):>8} {fmt(r['net_t'], '+.1f'):>5} {fmt(r['placebo_1h'], '+.4f'):>8} "
              f"{fmt(r['placebo_t'], '+.1f'):>5}")
    print(f"\nBY SIDE (signed gross 1h: a taker SELL counts as right when the token then falls)")
    print(f"{'domain':12} {'BUY 1h':>9} {'t':>5} {'mk':>4} {'SELL 1h':>9} {'t':>5} {'mk':>4}")
    for name in names:
        r = report[name]
        print(f"{name:12} {fmt(r['buy_1h'], '+.4f'):>9} {fmt(r['buy_t'], '+.1f'):>5} {r['buy_markets']:>4} "
              f"{fmt(r['sell_1h'], '+.4f'):>9} {fmt(r['sell_t'], '+.1f'):>5} {r['sell_markets']:>4}")
    print(f"\ndone in {(time.time()-t0)/60:.1f} min -> {pm.DATA_DIR / 'domain_scan.json'}")


if __name__ == "__main__":
    main()
