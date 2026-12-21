"""How far W2's point-in-time skill features could lean on unverified settlements (2026-09-27 review).

Stage A's finance markets (stage_c/data/markets.parquet) take resolved_at from Gamma's closedTime and
payouts from markets.market_entry: UMA status "resolved", OR a closed market whose top price is >= 0.99.
Corpus skill stats count a market once resolved_at <= T. This asks Gamma, per finance market, for the
verified settlement (umaResolutionStatus, umaEndDate = UMA finalisation) and measures:
  1. payouts resting on the price rule only (not umaResolutionStatus == resolved);
  2. closedTime earlier than umaEndDate (a market counted as resolved before its settlement was final);
  3. the (market, weekly cutoff) pairs actually exposed: resolved_at <= T < umaEndDate, or payout
     from the price rule only, among the 116 cutoffs the corpus uses;
  4. payouts that disagree with Gamma's final prices.
Read-only; needs WARP. Writes data/settlement_check.json.

    python settlement_check.py
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
os.environ.setdefault("PM_DATA_DIR", str(HERE / "data"))
import markets  # noqa: E402
import pm  # noqa: E402

STAGE_C = HERE.parent / "stage_c" / "data"
FIELDS = ("conditionId", "closed", "closedTime", "umaEndDate", "umaResolutionStatus", "outcomePrices", "endDate")


def fetch(batch):
    body = markets.gamma_get("/markets", {"condition_ids": batch, "closed": "true", "limit": len(batch)})
    rows = body if isinstance(body, list) else body.get("data") or []
    return [{k: r.get(k) for k in FIELDS} for r in rows]


def ts(x):
    t = pd.to_datetime(x, errors="coerce", utc=True)
    return t.tz_localize(None) if t is not pd.NaT and t is not None and not pd.isna(t) else pd.NaT


def main():
    m = pd.read_parquet(STAGE_C / "markets.parquet", columns=["condition_id", "payouts", "resolved_at", "closed"])
    used = m[m.payouts.notna() & m.resolved_at.notna()].copy()  # what the skill stats can count
    ids = used.condition_id.tolist()
    batches = [ids[i:i + markets.BATCH] for i in range(0, len(ids), markets.BATCH)]
    markets._gamma_slots = threading.Semaphore(12)
    t0 = time.time()
    with ThreadPoolExecutor(12) as pool:
        got = [r for rows in pool.map(fetch, batches) for r in rows]
    print(f"{len(ids):,} finance markets with payouts; Gamma returned {len(got):,} in {time.time() - t0:.0f}s", flush=True)
    g = pd.DataFrame(got).drop_duplicates("conditionId").rename(columns={"conditionId": "condition_id"})
    d = used.merge(g, on="condition_id", how="left")
    d["uma_end"] = d.umaEndDate.map(ts)
    d["closed_t"] = d.closedTime.map(ts)
    d["res"] = pd.to_datetime(d.resolved_at)
    d["verified"] = d.umaResolutionStatus.eq("resolved")
    d["gap_h"] = (d.uma_end - d.res).dt.total_seconds() / 3600  # > 0: counted as resolved before UMA finalised

    def final_payout(s):
        p = markets.parse_list(s)
        return [float(x) for x in p] if p else None
    d["gamma_final"] = d.outcomePrices.map(final_payout)
    d["disagree"] = [bool(a is not None and b is not None and len(a) == len(b)
                          and any(abs(x - y) > 0.5 for x, y in zip(a, b)))
                     for a, b in zip(d.payouts, d.gamma_final)]

    first = date(2024, 7, 1)
    cuts = [pd.Timestamp(first + timedelta(weeks=k)) for k in range(116)]
    exposed_pairs = unverified_pairs = 0
    for _, r in d.iterrows():
        if pd.isna(r.res):
            continue
        if not r.verified:
            unverified_pairs += sum(1 for T in cuts if r.res <= T)
        elif pd.notna(r.uma_end) and r.uma_end > r.res:
            exposed_pairs += sum(1 for T in cuts if r.res <= T < r.uma_end)
    counted_pairs = sum(sum(1 for T in cuts if r <= T) for r in d.res.dropna())

    n = len(d)
    out = {
        "finance_markets_with_payouts": n,
        "found_on_gamma": int(d.closedTime.notna().sum()),
        "uma_status_counts": d.umaResolutionStatus.fillna("<none>").value_counts().to_dict(),
        "payout_rests_on_price_rule_only": int((~d.verified).sum()),
        "uma_end_missing_among_verified": int((d.verified & d.uma_end.isna()).sum()),
        "resolved_at_before_uma_end_gt_1h": int((d.gap_h > 1).sum()),
        "resolved_at_before_uma_end_gt_24h": int((d.gap_h > 24).sum()),
        "gap_h_quantiles_verified": d.loc[d.verified, "gap_h"].quantile([.01, .5, .99, 1.0]).round(3).to_dict(),
        "payout_disagrees_with_gamma_final": int(d.disagree.sum()),
        "market_cutoff_pairs_counted": int(counted_pairs),
        "pairs_exposed_resolved_before_uma_end": int(exposed_pairs),
        "pairs_on_unverified_payout": int(unverified_pairs),
    }
    print(json.dumps(out, indent=1, default=str))
    (HERE / "data" / "settlement_check.json").write_text(json.dumps(out, indent=1, default=str))
    bad = d[(d.gap_h > 1) | ~d.verified | d.disagree]
    bad[["condition_id", "res", "closed_t", "uma_end", "umaResolutionStatus", "payouts", "gamma_final", "gap_h"]].to_csv(
        HERE / "data" / "settlement_check_flagged.csv", index=False)
    print(f"flagged rows -> data/settlement_check_flagged.csv ({len(bad):,})")


if __name__ == "__main__":
    sys.exit(main())
