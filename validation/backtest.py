"""Paper-trade a group of wallets out of sample, paying the costs a real copier pays.

Rules, fixed before any result was seen:
  * only taker buys (see triggers.py) on politics markets that resolved after the trade;
  * entry at the first quoted price DELAY_S after the source fill, never their price;
  * a half-spread added on entry, so we cross the book like a real taker would;
  * flat STAKE per trade, so one whale cannot manufacture the result;
  * skip entries above MAX_ENTRY or below MIN_ENTRY, where there is no room to profit;
  * at most MAX_PER_MARKET_DAY trades per market per day, so one market cannot dominate.

Statistics are clustered by market: fifty trades on one market are one bet, not fifty, so
the t-statistic is computed across market-level returns and a bootstrap resamples markets.
"""
import random
import statistics
from collections import defaultdict

DELAY_S = 300  # 5 minutes, per the project rules
HALF_SPREAD = 0.005
STAKE = 100.0
MIN_ENTRY, MAX_ENTRY = 0.05, 0.95
MAX_PER_MARKET_DAY = 3
HORIZONS = {"1h": 3600, "24h": 86400}


def simulate(triggers, cache, delay_s=DELAY_S, half_spread=HALF_SPREAD,
             min_entry=MIN_ENTRY, max_entry=MAX_ENTRY, per_market_day=MAX_PER_MARKET_DAY,
             horizons=None):
    """One trade per accepted trigger. Returns trades plus why the rest were dropped."""
    horizons = HORIZONS if horizons is None else horizons
    trades, drops = [], defaultdict(int)
    used = defaultdict(int)
    for t in sorted(triggers, key=lambda r: r["ts"]):
        key = (t["condition_id"], t["ts"] // 86400)
        if used[key] >= per_market_day:
            drops["per_market_day_cap"] += 1
            continue
        entry = cache.at(t["token_id"], t["ts"] + delay_s)
        if entry is None:
            drops["no_price_after_delay"] += 1
            continue
        if not min_entry <= entry <= max_entry:
            drops["entry_out_of_band"] += 1
            continue
        cost = entry + half_spread
        if not 0 < cost < 1:
            drops["cost_out_of_band"] += 1
            continue
        used[key] += 1
        shares = STAKE / cost
        trade = {"wallet": t["wallet"], "condition_id": t["condition_id"], "token_id": t["token_id"],
                 "ts": t["ts"], "title": t["title"], "their_price": t["price"], "entry": entry,
                 "cost": cost, "slippage": entry - t["price"], "outcome_value": t["outcome_value"],
                 "shares": shares, "pnl_hold": shares * (t["outcome_value"] - cost),
                 "ret_hold": (t["outcome_value"] - cost) / cost, "notional": t["notional"]}
        for name, seconds in horizons.items():
            later = cache.at(t["token_id"], t["ts"] + seconds)
            trade[f"px_{name}"] = later
            # exiting is also a crossing, so the half-spread is paid again on the way out
            trade[f"ret_{name}"] = ((later - half_spread) - cost) / cost if later is not None else None
            trade[f"drift_{name}"] = (later - entry) if later is not None else None
        trades.append(trade)
    return trades, dict(drops)


def cluster_stats(trades, field="ret_hold"):
    """Aggregate to one observation per market, then test across markets."""
    by_market = defaultdict(list)
    for t in trades:
        if t.get(field) is not None:
            by_market[t["condition_id"]].append(t[field])
    per_market = [statistics.fmean(v) for v in by_market.values()]
    if len(per_market) < 3:
        return {"markets": len(per_market), "mean": None, "t_stat": None}
    mean = statistics.fmean(per_market)
    stdev = statistics.stdev(per_market)
    return {"markets": len(per_market), "mean": mean,
            "t_stat": mean / (stdev / len(per_market) ** 0.5) if stdev > 0 else None,
            "median": statistics.median(per_market)}


def bootstrap(trades, field="ret_hold", rounds=2000, seed=0):
    """Resample MARKETS with replacement: the 5th-95th percentile of the mean return."""
    by_market = defaultdict(list)
    for t in trades:
        if t.get(field) is not None:
            by_market[t["condition_id"]].append(t[field])
    markets = [statistics.fmean(v) for v in by_market.values()]
    if len(markets) < 5:
        return (None, None)
    rng = random.Random(seed)
    n = len(markets)
    means = sorted(statistics.fmean(rng.choices(markets, k=n)) for _ in range(rounds))
    return (means[int(rounds * 0.05)], means[int(rounds * 0.95)])


def summarize(trades, label="", horizons=None):
    horizons = HORIZONS if horizons is None else horizons
    if not trades:
        return {"label": label, "trades": 0}
    hold = cluster_stats(trades, "ret_hold")
    lo, hi = bootstrap(trades, "ret_hold")
    wins = sum(t["outcome_value"] >= 0.99 for t in trades)
    row = {
        "label": label,
        "trades": len(trades),
        "markets": hold["markets"],
        "wallets": len({t["wallet"] for t in trades}),
        "mean_ret_per_market": hold["mean"],
        "t_stat_clustered": hold["t_stat"],
        "boot_lo": lo, "boot_hi": hi,
        "total_pnl_flat": sum(t["pnl_hold"] for t in trades),
        "pnl_per_trade": sum(t["pnl_hold"] for t in trades) / len(trades),
        "win_rate": wins / len(trades),
        "median_entry": statistics.median(t["entry"] for t in trades),
        "median_slippage": statistics.median(t["slippage"] for t in trades),
    }
    for name in horizons:
        drift = [t[f"drift_{name}"] for t in trades if t.get(f"drift_{name}") is not None]
        row[f"mean_drift_{name}"] = statistics.fmean(drift) if drift else None
        exit_stats = cluster_stats(trades, f"ret_{name}")
        row[f"ret_{name}_mean"] = exit_stats["mean"]
        row[f"ret_{name}_t"] = exit_stats["t_stat"]
    return row


def table(rows, columns=("label", "trades", "markets", "mean_ret_per_market", "t_stat_clustered",
                         "boot_lo", "boot_hi", "pnl_per_trade", "win_rate", "mean_drift_1h",
                         "mean_drift_24h")):
    widths = {c: max(len(c), 11) for c in columns}
    out = [" ".join(c.rjust(widths[c]) for c in columns)]
    for row in rows:
        cells = []
        for c in columns:
            v = row.get(c)
            if v is None:
                text = "—"
            elif isinstance(v, float):
                text = f"{v:,.4f}" if abs(v) < 100 else f"{v:,.0f}"
            else:
                text = str(v)
            cells.append(text.rjust(widths[c]))
        out.append(" ".join(cells))
    return "\n".join(out)
