"""Cheap first pass over every board wallet, so the full-history download can skip market makers.

Per wallet (~8 calls, versus thousands for a market maker's full history):
  /v2/user-volume  lifetime fill count + USD volume, known BEFORE any fill download
  /v2/user-stats   distinct markets, biggest win, join date, and the all-time PnL breakdown
                   (realized PnL, maker rebates, liquidity-reward income)
  /v2/trades       newest 1,000 fills + the taker fills in the same time span -> maker share sample
  /v2/positions    every position (one row per market outcome): finished bets give edge and win rate
Market outcomes and politics tags come from markets.py.

Code flags obvious market makers (likely_market_maker) only to decide what to download;
Jev still classifies every wallet from these stats later.
Output: <data>/triage/<wallet>.json (+ .positions.jsonl.gz raw), <data>/triage_summary.csv,
live sheet tab "triage". Resumable: finished wallets are skipped.

Colab: triage.run(board_path, sheet=LiveSheet(gc, title, "triage", triage.COLUMNS));
       queue = triage.deep_queue(board_path)
"""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import compute_stats
import pm
from fetch_wallets import POSITION_FIELDS, Progress, fill_hash
from markets import MarketCache

SAMPLE_FILLS = 1000
# Market-maker rule: every condition must hold. Directional whales who use limit orders
# have a high maker share but hold one side and earn a real margin, so they stay in the queue.
MM_MIN_SAMPLE_FILLS = 200
MM_MIN_MAKER_SHARE = 0.80
MM_MIN_BOTH_SIDES = 0.30
MM_MAX_ABS_MARGIN = 0.02  # |all-time PnL| / USD volume
# A full history is only worth downloading for wallets whose trading carries a thesis.
# High-frequency bots quote thousands of markets for a razor margin (their measured politics
# edge is ~+0.008), and wallets that barely touch the domain cannot inform a politics signal.
BOT_MIN_MARKETS = 2000
BOT_MAX_ABS_MARGIN = 0.03
DOMAIN_MIN_SHARE = 0.4
DOMAIN_MIN_MARKETS = 30
COLUMNS = ("wallet", "user_name", "rank_pnl", "rank_volume", "leaderboard_pnl", "likely_market_maker",
           "lifetime_fills", "volume_usdc", "pnl_margin", "markets", "all_time_pnl", "biggest_win",
           "maker_rebate_usdc", "reward_income_usdc", "maker_share_sample", "sample_fills", "sample_days", "sample_buy_share", "positions", "resolved_markets",
           "win_rate", "avg_entry_price", "edge_per_bet", "edge_t_stat", "both_sides_share", "politics_share",
           "politics_resolved_markets", "politics_win_rate", "politics_edge_per_bet", "politics_edge_t_stat",
           "longshot_share", "favorite_share", "realized_pnl_usdc", "enough_sample", "join_date")


def payload(body):
    return (body.get("data") if isinstance(body, dict) and "data" in body else body) or {}


def number(value):
    """A JSON number as float, else None; the API marks unavailable values null, never 0."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def maker_sample(wallet):
    """Maker share of the newest fills: taker-only fills in the same time span are matched out."""
    fills = pm.get("/v2/trades", {"user": wallet, "taker_only": "false", "start": 1,
                                  "limit": SAMPLE_FILLS}).get("data") or []
    stamps = [f["timestamp"] for f in fills if f.get("timestamp")]
    if not stamps:
        return {"sample_fills": 0}
    lo, hi = min(stamps), max(stamps)
    taker_rows, _ = pm.walk("/v2/trades", {"user": wallet, "taker_only": "true", "start": lo, "end": hi,
                                           "limit": 1000}, max_rows=SAMPLE_FILLS * 3)
    taker = Counter(fill_hash(r) for r in taker_rows)
    makers = 0
    for f in fills:
        h = fill_hash(f)
        if taker[h] > 0:
            taker[h] -= 1
        else:
            makers += 1
    return {"sample_fills": len(fills), "maker_share_sample": makers / len(fills), "sample_days": (hi - lo) / 86400,
            "sample_buy_share": sum(f.get("side") == "BUY" for f in fills) / len(fills)}


def likely_market_maker(s):
    if (s.get("sample_fills") or 0) < MM_MIN_SAMPLE_FILLS:
        return False
    thin_margin = s.get("pnl_margin") is None or abs(s["pnl_margin"]) < MM_MAX_ABS_MARGIN
    return ((s.get("maker_share_sample") or 0) >= MM_MIN_MAKER_SHARE
            and (s.get("both_sides_share") or 0) >= MM_MIN_BOTH_SIDES and thin_margin)


def worth_full_history(s):
    """Skip market makers, breadth-without-margin bots, and wallets outside the domain."""
    if s.get("likely_market_maker"):
        return False
    margin = abs(s.get("pnl_margin") or 1)
    if (s.get("resolved_markets") or 0) > BOT_MIN_MARKETS and margin < BOT_MAX_ABS_MARGIN:
        return False
    return ((s.get("politics_share") or 0) >= DOMAIN_MIN_SHARE
            or (s.get("politics_resolved_markets") or 0) >= DOMAIN_MIN_MARKETS)


def triage_wallet(wallet, board_row, markets, progress):
    volume = payload(pm.get("/v2/user-volume", {"user": wallet}))
    profile = payload(pm.get("/v2/user-stats", {"user": wallet}))
    sample = maker_sample(wallet)
    progress.page(wallet, "positions", 0, sample["sample_fills"])
    by_status = {}
    for status in compute_stats.POSITION_STATUSES:
        params = {"user": wallet, "status": status, "limit": 1000}
        if status != "CLOSED":  # the API rejects include_archived with CLOSED
            params["include_archived"] = "true"
        # Keep only the fields the stats use: raw rows carry titles/icons/slugs and a market
        # maker's 200k+ positions would otherwise hold a gigabyte per worker.
        rows, _ = pm.walk("/v2/positions", params, max_rows=10 ** 9)
        by_status[status] = [{k: r.get(k) for k in POSITION_FIELDS} for r in rows]
        progress.page(wallet, f"positions_{status}", len(by_status[status]), len(by_status[status]))
    positions = compute_stats.merge_positions(by_status)
    markets.ensure({p["condition_id"] for p in positions if p.get("condition_id")})
    stats, bets = compute_stats.position_stats(positions, markets)

    pnl_point = profile.get("all_time_pnl") or {}  # a UserPnlPoint object, or null
    volume_usdc, pnl = number(volume.get("volume_usdc")), number(pnl_point.get("realized_pnl"))
    stats.update(sample, lifetime_fills=volume.get("trade_count"), volume_usdc=volume_usdc,
                 markets=profile.get("trades"), all_time_pnl=pnl, biggest_win=number(profile.get("biggest_win")),
                 maker_rebate_usdc=number(pnl_point.get("maker_rebate")),
                 reward_income_usdc=number(pnl_point.get("reward_income")), join_date=profile.get("join_date"),
                 pnl_margin=pnl / volume_usdc if pnl is not None and volume_usdc else None)
    stats["likely_market_maker"] = likely_market_maker(stats)

    out = pm.DATA_DIR / "triage"
    out.mkdir(parents=True, exist_ok=True)
    raw = out / f"{wallet}.positions.jsonl.gz"
    raw.unlink(missing_ok=True)
    pm.append_jsonl_gz(raw, positions)
    result = {"wallet": wallet, "leaderboard": board_row, "stats": stats, "sample_bets": bets}
    pm.write_json(out / f"{wallet}.json", result)  # written last: its presence marks the wallet done
    return result


def load_results(wallets):
    paths = (pm.DATA_DIR / "triage" / f"{w}.json" for w in wallets)
    return [pm.read_json(p) for p in paths if p.exists()]


def run(board_path, workers=12, limit=0, sheet=None, tick_s=15):
    board = pm.read_json(Path(board_path))["wallets"][:limit or None]
    by_wallet = {w["wallet"]: w for w in board}
    done = load_results(by_wallet)
    rows = [compute_stats.summary_row(r, COLUMNS) for r in done]
    (pm.DATA_DIR / "triage_summary.csv").unlink(missing_ok=True)
    compute_stats.append_csv(rows, "triage_summary.csv", COLUMNS)
    if sheet:
        sheet.reset_rows(rows)
    todo = [w for w in by_wallet if w not in {r["wallet"] for r in done}]
    print(f"{len(by_wallet)} wallets: {len(done)} triaged, {len(todo)} to go", flush=True)

    markets, progress, failures = MarketCache(), Progress(len(by_wallet), len(done)), []
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = {pool.submit(triage_wallet, w, by_wallet[w], markets, progress): w for w in todo}
    try:
        while pending:
            finished, _ = wait(pending, timeout=tick_s, return_when=FIRST_COMPLETED)
            new_rows = []
            for fut in finished:
                wallet = pending.pop(fut)
                try:
                    result = fut.result()
                except Exception as err:  # one bad wallet must not stop the pass; retried on the next run
                    progress.finish(wallet, ok=False)
                    failures.append([wallet, repr(err)])
                    print(f"FAIL {wallet}: {err!r}", flush=True)
                    continue
                progress.finish(wallet, ok=True)
                s = result["stats"]
                print(f"[{progress.done}/{progress.total}] {wallet} fills={s.get('lifetime_fills')} "
                      f"maker~{s.get('maker_share_sample')} resolved={s.get('resolved_markets')} "
                      f"MM={s['likely_market_maker']}", flush=True)
                new_rows.append(compute_stats.summary_row(result, COLUMNS))
            if new_rows:
                compute_stats.append_csv(new_rows, "triage_summary.csv", COLUMNS)
            if sheet:
                sheet.add_rows(new_rows)
                sheet.flush(progress.snapshot())
            markets.save(min_interval_s=300)
    except KeyboardInterrupt:
        print("stopping after the wallets in flight; finished ones are saved, re-run to resume", flush=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        markets.save()
        if sheet:
            sheet.flush(progress.snapshot(), force=True)
        if failures:
            pm.write_json(pm.DATA_DIR / "triage_failures.json", failures)
            print(f"{len(failures)} failed (see triage_failures.json); re-run to retry them", flush=True)


def deep_queue(board_path):
    """Wallets worth a full-history download: not market makers, smallest first."""
    board = [w["wallet"] for w in pm.read_json(Path(board_path))["wallets"]]
    results = load_results(board)
    keep = [r for r in results if worth_full_history(r["stats"])]
    unknown_size = float("inf")  # wallets whose fill count failed to load go last
    keep.sort(key=lambda r: unknown_size if r["stats"].get("lifetime_fills") is None else r["stats"]["lifetime_fills"])
    fills = lambda rs: sum(r["stats"].get("lifetime_fills") or 0 for r in rs)
    skipped = [r for r in results if not worth_full_history(r["stats"])]
    print(f"deep queue: {len(keep)} wallets ({fills(keep):,} fills); skipping {len(skipped)} market makers, bots and "
          f"off-domain wallets ({fills(skipped):,} fills); {len(board) - len(results)} not triaged yet")
    return [r["wallet"] for r in keep]
