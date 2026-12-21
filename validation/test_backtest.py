"""Offline tests for the backtest chain: pit.py, triggers.py, backtest.py.

No network. Each test pins a rule that, if it broke, would silently produce a
profitable-looking backtest rather than an error.

    python test_backtest.py
"""
import statistics
import sys

import backtest
import pit
import triggers


class FakeCache:
    """Price series per token: {token: [(ts, price), ...]} sorted."""

    def __init__(self, series):
        self.series = series

    def at(self, token, ts, max_wait_s=1800):
        for t, p in self.series.get(token, []):
            if t >= ts:
                return p if t - ts <= max_wait_s else None
        return None


def check(name, got, want):
    if got != want:
        print(f"FAIL {name}: got {got!r}, want {want!r}")
        return 1
    print(f"  ok  {name}")
    return 0


def test_outcome_index_prefers_label():
    """The real bug: /v2/trades said index 1, Gamma's token order said 0, and 0 was right."""
    fails = 0
    market = {"outcomes": ["Yes", "No"], "payouts": [0.0, 1.0]}
    book = {"outcome": "Yes", "outcome_index": 1}  # index is wrong, label is right
    fails += check("label beats a wrong index", pit.outcome_index(book, market), 0)
    value, idx = triggers.outcome_value(book, market)
    fails += check("bet scored as a loss", value, 0.0)

    # no labels cached -> fall back to the reported index rather than dropping the bet
    fails += check("falls back to reported index",
                   pit.outcome_index(book, {"payouts": [0.0, 1.0]}), 1)
    # an ambiguous label is worse than no answer: refuse rather than guess
    dupe = {"outcomes": ["Yes", "Yes"], "payouts": [1.0, 0.0]}
    fails += check("ambiguous label falls back", pit.outcome_index(book, dupe), 1)
    return fails


def test_bets_stop_at_the_cutoff():
    """A market that resolved AFTER T must not count: at T the answer was unknown."""
    markets = {
        "before": {"payouts": [1.0, 0.0], "outcomes": ["Yes", "No"], "politics": True,
                   "resolved_at": "2026-01-01T00:00:00Z"},
        "after": {"payouts": [1.0, 0.0], "outcomes": ["Yes", "No"], "politics": True,
                  "resolved_at": "2026-06-01T00:00:00Z"},
    }
    books = {}
    for name in ("before", "after"):
        books[name] = {"condition_id": name, "title": name, "outcome": "Yes", "outcome_index": 0,
                       "buy_size": 10.0, "buy_cost": 4.0, "sell_size": 0.0, "sell_proceeds": 0.0,
                       "first_buy": 1735689600, "last_ts": 1735689600}
    cutoff = pit.cutoff_ts("2026-03-01")
    bets = pit.bets_before(books, cutoff, markets)
    fails = check("only the pre-cutoff market counts", [b["condition_id"] for b in bets], ["before"])
    fails += check("edge uses fill VWAP", round(bets[0]["edge"], 3), 0.6)  # 1.0 - (4/10)
    return fails


def test_entry_is_delayed_and_costed():
    """Entry must be the price AFTER the delay, plus a spread, never the source fill price."""
    token = "t1"
    cache = FakeCache({token: [(1000, 0.40), (1300, 0.50), (4600, 0.60), (87400, 0.70)]})
    trig = [{"wallet": "w", "condition_id": "c", "token_id": token, "ts": 1000, "title": "m",
             "price": 0.40, "notional": 500.0, "outcome_value": 1.0}]
    trades, drops = backtest.simulate(trig, cache, delay_s=300, half_spread=0.01)
    fails = check("one trade", len(trades), 1)
    t = trades[0]
    fails += check("entry is the +5min price, not theirs", t["entry"], 0.50)
    fails += check("spread paid on entry", round(t["cost"], 4), 0.51)
    fails += check("slippage recorded", round(t["slippage"], 4), 0.10)
    fails += check("hold return net of cost", round(t["ret_hold"], 4), round((1.0 - 0.51) / 0.51, 4))
    # exiting is a crossing too, so the spread is paid again
    fails += check("24h exit pays the spread twice", round(t["ret_24h"], 4),
                   round(((0.70 - 0.01) - 0.51) / 0.51, 4))
    fails += check("no drops", drops, {})
    return fails


def test_illiquid_and_extreme_entries_are_dropped():
    fails = 0
    cache = FakeCache({"dead": [(1000, 0.4)], "rich": [(1000, 0.4), (1300, 0.99)]})
    dead = [{"wallet": "w", "condition_id": "c", "token_id": "dead", "ts": 1000, "title": "m",
             "price": 0.4, "notional": 500.0, "outcome_value": 1.0}]
    trades, drops = backtest.simulate(dead, cache)
    fails += check("no print after the delay -> no trade", len(trades), 0)
    fails += check("drop reason recorded", drops, {"no_price_after_delay": 1})

    rich = [{"wallet": "w", "condition_id": "c", "token_id": "rich", "ts": 1000, "title": "m",
             "price": 0.4, "notional": 500.0, "outcome_value": 1.0}]
    trades, drops = backtest.simulate(rich, cache)
    fails += check("0.99 entry is out of band", drops, {"entry_out_of_band": 1})
    return fails


def test_per_market_day_cap():
    """One market cannot dominate: at most MAX_PER_MARKET_DAY trades per market per day."""
    cache = FakeCache({"t": [(t, 0.5) for t in range(0, 200000, 60)]})
    same_day = [{"wallet": "w", "condition_id": "c", "token_id": "t", "ts": 1000 + i * 60,
                 "title": "m", "price": 0.5, "notional": 100.0, "outcome_value": 1.0} for i in range(10)]
    trades, drops = backtest.simulate(same_day, cache, per_market_day=3)
    fails = check("cap applied", len(trades), 3)
    fails += check("the rest are dropped", drops, {"per_market_day_cap": 7})
    return fails


def test_stats_cluster_by_market():
    """40 trades on one market and 1 on another is 2 observations, not 41."""
    trades = [{"condition_id": "a", "ret_hold": 1.0, "wallet": "w"} for _ in range(40)]
    trades += [{"condition_id": "b", "ret_hold": -1.0, "wallet": "w"}]
    trades += [{"condition_id": "c", "ret_hold": 0.0, "wallet": "w"}]
    stats = backtest.cluster_stats(trades)
    fails = check("markets counted, not trades", stats["markets"], 3)
    fails += check("mean is per market", round(stats["mean"], 6), 0.0)
    # the naive per-trade mean would be strongly positive; clustering must kill that
    naive = statistics.fmean(t["ret_hold"] for t in trades)
    fails += check("naive per-trade mean would have disagreed", naive > 0.9, True)
    return fails


def main():
    tests = [test_outcome_index_prefers_label, test_bets_stop_at_the_cutoff,
             test_entry_is_delayed_and_costed, test_illiquid_and_extreme_entries_are_dropped,
             test_per_market_day_cap, test_stats_cluster_by_market]
    fails = 0
    for test in tests:
        print(test.__name__)
        fails += test()
    print("\nFAILURES:" if fails else "\nall backtest rules hold", fails or "")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
