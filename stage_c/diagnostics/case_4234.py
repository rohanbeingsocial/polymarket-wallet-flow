"""SS4 follow-up: (1) the $ effect of fully identical Postgres fill rows on the checked (market, week)
targets -- they cannot be classified as duplicates or legitimate identical partial fills without an
order id / log index, so only their size is reported; (2) inside W2's prediction for the reference
market 4234 on 2026-09-14 (labelled reconstruction): active vs inactive pairs, sign of e on the
active pairs, and the largest realised wallets' p and e.

    python diagnostics/case_4234.py      (from stage_c/)
"""
import json
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from common import OUT, RUN1, STAGE_C, Resources, versions, write_json

sys.path.insert(0, str(STAGE_C.parent / "stage_a"))
import db  # noqa: E402

NET = ("CASE WHEN outcome_idx=0 AND is_buy THEN price*size WHEN outcome_idx=0 THEN -price*size "
       "WHEN is_buy THEN -price*size ELSE price*size END")
res = Resources()


def dup_effect(cur, market_id, T):
    a, b = datetime.fromisoformat(T), datetime.fromisoformat(T) + timedelta(days=7)
    cur.execute(f"""
        WITH f AS (SELECT * FROM fills WHERE market_id = %(m)s AND ts > %(a)s AND ts <= %(b)s AND is_taker),
             d AS (SELECT DISTINCT tx_hash, wallet_id, outcome_idx, is_buy, price, size, ts FROM f),
             pw_all AS (SELECT wallet_id, sum(price*size) g, sum({NET}) n FROM f GROUP BY 1),
             pw_d AS (SELECT wallet_id, sum(price*size) g, sum({NET}) n FROM d GROUP BY 1)
        SELECT (SELECT sum(n) FROM pw_all WHERE g >= 10), (SELECT sum(n) FROM pw_d WHERE g >= 10),
               (SELECT count(*) FROM f) - (SELECT count(*) FROM d),
               (SELECT sum(price*size) FROM f) - (SELECT sum(price*size) FROM d)""", {"m": market_id, "a": a, "b": b})
    n_all, n_dist, extra_rows, extra_usd = cur.fetchone()
    return {"T": T, "market_id": market_id, "net_all_rows": n_all, "net_identical_rows_collapsed": n_dist,
            "identical_taker_rows_extra": extra_rows, "identical_taker_usd_extra": extra_usd,
            "relative_net_change": (n_all - n_dist) / abs(n_all) if n_all else None}


def main():
    checked = json.loads((OUT / "dwd.json").read_text())["raw_tape_checks"]
    c = db.connect()
    c.set_session(readonly=True)
    dups = []
    with c, c.cursor() as cur:
        cur.execute("SET TIME ZONE 'UTC'")
        for x in checked:
            dups.append(dup_effect(cur, x["market_id"], x["T"]))
            res.tick()
    act = pd.read_parquet(OUT / "recon" / "active_sep.parquet")
    mk = pd.read_parquet(OUT / "recon" / "market_sep.parquet")
    act["T"], mk["T"] = pd.to_datetime(act["T"]), pd.to_datetime(mk["T"])
    t = pd.Timestamp("2026-09-14")
    a = act[(act["T"] == t) & (act.market_id == 4234)].copy()
    m = mk[(mk["T"] == t) & (mk.market_id == 4234)].iloc[0]
    d = a[a.net.abs() >= 10]
    top = a.reindex(a.net.abs().sort_values(ascending=False).index).head(10)
    sealed = pd.read_parquet(RUN1 / "sep_markets.parquet")
    s = sealed[(pd.to_datetime(sealed["T"]) == t) & (sealed.market_id == 4234)].iloc[0]
    case = {"recon_W2": float(m.recon_W2), "sealed_W2": float(s.pred_W2), "candidate_pairs": int(m.pairs),
            "expected_active": float(m.sum_p), "actual_active": int(m.n_active),
            "sum_pe_active_pairs": float(m.pe_active), "sum_pe_inactive_pairs": float(m.recon_W2 - m.pe_active),
            "S1_sum_e_active": float(m.e_active), "S2_sum_p_net_active": float(m.p_net_active),
            "realised_cand_net": float(m.net_active),
            "directional_active": len(d), "share_actual_yes": float((d.net > 0).mean()),
            "share_e_yes": float((d.e > 0).mean()), "sign_accuracy": float((np.sign(d.e) == np.sign(d.net)).mean()),
            "usd_weighted_sign_accuracy": float(((np.sign(d.e) == np.sign(d.net)) * d.net.abs()).sum() / d.net.abs().sum()),
            "top10_realised_wallets": top[["wallet_id", "p", "e", "net"]].round(3).to_dict(orient="records")}
    write_json("case_4234.json", {"what": "duplicate-row $ effect on checked markets + W2 inside market 4234 (reconstruction)",
                                  "identical_rows_effect": dups, "market_4234_2026_09_14": case,
                                  "versions": versions(), "resources": res.record()})
    print(pd.DataFrame(dups).round(5).to_string())
    print(json.dumps(case, indent=1))


if __name__ == "__main__":
    main()
