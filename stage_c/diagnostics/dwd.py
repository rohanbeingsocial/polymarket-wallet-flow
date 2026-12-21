"""SS4: the dollar-weighted direction (DWD) failure, decomposed market by market.

    DWD(model, T) = sum_m sign(pred_m) * actual_m / sum_m |actual_m|      (actual = net_10_7d)

For every test cutoff: DWD of sealed W2 and sealed M (checked against the original evaluation
record), each market's contribution, the M-minus-W2 advantage per market and per event, the
largest contributors with their candidate / all-wallet targets, predictions, candidate counts and
coverage, and the concentration of |actual| in the top market. Influence: leave-one-event-out for
DWD (per cutoff) and for the registered pooled Spearman difference (all cutoffs; opponents fixed as
registered). The official score is never filtered.

The largest contributors (top 2 per cutoff by |advantage|) are checked against the raw Postgres
tape (read-only, session in UTC): outcome labels, side/outcome mapping to YES $, maker/taker split,
exact-duplicate rows and duplicate (tx_hash, wallet, outcome, side, price, size) keys, label
timestamps inside (T, T+7d], and wallet concentration.

    python diagnostics/dwd.py      (from stage_c/)
"""
import json
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from common import DATA, RUN1, RUN3, STAGE_C, TEST_FOLDS, Resources, load_markets, sha256, spearman, versions, write_json

sys.path.insert(0, str(STAGE_C.parent / "stage_a"))
import db  # noqa: E402  (Postgres, read-only use)

REG_OPP = {"jun": "M", "jul": "M", "aug": "M", "sep": "A"}  # the registered monthly opponents (reproduce.json)
res = Resources()


def dwd(pred, act):
    return float((np.sign(pred) * act).sum() / np.abs(act).sum()) if np.abs(act).sum() else 0.0


def pg_check(cur, market_id, T):
    T0, T1 = datetime.fromisoformat(T), datetime.fromisoformat(T) + timedelta(days=7)
    cur.execute("SELECT question, outcomes::text, neg_risk FROM markets WHERE id = %s", (market_id,))
    question, outcomes, neg_risk = cur.fetchone()
    cur.execute("""
        WITH f AS (SELECT * FROM fills WHERE market_id = %(m)s AND ts > %(a)s AND ts <= %(b)s)
        SELECT count(*), count(*) FILTER (WHERE is_taker), count(DISTINCT tx_hash),
               min(ts), max(ts),
               sum(price*size) FILTER (WHERE is_taker),
               sum(CASE WHEN outcome_idx=0 AND is_buy THEN price*size WHEN outcome_idx=0 THEN -price*size
                        WHEN is_buy THEN -price*size ELSE price*size END) FILTER (WHERE is_taker),
               sum(price*size) FILTER (WHERE is_taker AND outcome_idx=0 AND is_buy),
               sum(price*size) FILTER (WHERE is_taker AND outcome_idx=0 AND NOT is_buy),
               sum(price*size) FILTER (WHERE is_taker AND outcome_idx=1 AND is_buy),
               sum(price*size) FILTER (WHERE is_taker AND outcome_idx=1 AND NOT is_buy)
        FROM f""", {"m": market_id, "a": T0, "b": T1})
    (n, n_taker, n_tx, t_min, t_max, taker_usd, taker_net, buy_yes, sell_yes, buy_no, sell_no) = cur.fetchone()
    cur.execute("""
        SELECT count(*) - count(DISTINCT (tx_hash, wallet_id, outcome_idx, is_buy, price, size, ts, is_taker))
        FROM fills WHERE market_id = %(m)s AND ts > %(a)s AND ts <= %(b)s""", {"m": market_id, "a": T0, "b": T1})
    exact_dup = cur.fetchone()[0]
    cur.execute("""
        SELECT count(*) FROM (SELECT tx_hash, wallet_id, outcome_idx, is_buy, price, size, count(*) c
                              FROM fills WHERE market_id = %(m)s AND ts > %(a)s AND ts <= %(b)s
                              GROUP BY 1,2,3,4,5,6 HAVING count(*) > 1) t""", {"m": market_id, "a": T0, "b": T1})
    dup_keys = cur.fetchone()[0]
    # taker net per wallet, >= $10 taker gross (the target's definition), and concentration
    cur.execute("""
        SELECT wallet_id, sum(price*size) g,
               sum(CASE WHEN outcome_idx=0 AND is_buy THEN price*size WHEN outcome_idx=0 THEN -price*size
                        WHEN is_buy THEN -price*size ELSE price*size END) n
        FROM fills WHERE market_id = %(m)s AND ts > %(a)s AND ts <= %(b)s AND is_taker
        GROUP BY wallet_id HAVING sum(price*size) >= 10 ORDER BY abs(sum(CASE WHEN outcome_idx=0 AND is_buy THEN price*size
                 WHEN outcome_idx=0 THEN -price*size WHEN is_buy THEN -price*size ELSE price*size END)) DESC""",
                {"m": market_id, "a": T0, "b": T1})
    w = pd.DataFrame(cur.fetchall(), columns=["wallet_id", "g", "n"])
    # share of taker fills with a maker counterpart in the same transaction
    cur.execute("""
        WITH f AS (SELECT tx_hash, is_taker FROM fills WHERE market_id = %(m)s AND ts > %(a)s AND ts <= %(b)s),
             mk AS (SELECT DISTINCT tx_hash FROM f WHERE NOT is_taker)
        SELECT count(*) FILTER (WHERE mk.tx_hash IS NOT NULL)::float / greatest(count(*), 1)
        FROM f LEFT JOIN mk USING (tx_hash) WHERE f.is_taker""", {"m": market_id, "a": T0, "b": T1})
    maker_match = cur.fetchone()[0]
    net10 = float(w.n.sum()) if len(w) else 0.0
    return {"question": question, "outcomes": outcomes, "neg_risk": neg_risk, "fills": n, "taker_fills": n_taker,
            "distinct_tx": n_tx, "ts_min": str(t_min), "ts_max": str(t_max), "ts_inside_window": bool(
                t_min is None or (t_min.replace(tzinfo=None) > T0 and t_max.replace(tzinfo=None) <= T1)),
            "taker_usd": taker_usd, "taker_net_yes_all": taker_net, "taker_net_yes_ge10_pairs": net10,
            "taker_buy_yes_usd": buy_yes, "taker_sell_yes_usd": sell_yes, "taker_buy_no_usd": buy_no,
            "taker_sell_no_usd": sell_no, "exact_duplicate_rows": exact_dup, "duplicate_trade_keys": dup_keys,
            "taker_fills_with_maker_in_same_tx": maker_match, "wallets_ge10": len(w),
            "top1_wallet_share_abs_net": float(abs(w.n.iloc[0]) / w.n.abs().sum()) if len(w) else None,
            "top5_wallet_share_abs_net": float(w.n.abs().head(5).sum() / w.n.abs().sum()) if len(w) else None,
            "top1_wallet_net": float(w.n.iloc[0]) if len(w) else None}


def main():
    d = load_markets(RUN1)
    d["Tstr"] = pd.to_datetime(d["T"]).dt.date.astype(str)
    q = pd.read_parquet(DATA / "markets.parquet", columns=["id", "question"]).rename(columns={"id": "market_id"})
    d = d.merge(q, on="market_id", how="left", validate="many_to_one")
    rec = pd.DataFrame(json.loads((RUN3 / "eval_jun_jul_aug_sep.json").read_text())["per_cutoff"])
    per_cut, contributors, loeo_dwd = [], [], []
    for (f, t), g in d.groupby(["fold", "Tstr"], sort=False):
        act = g.net_10_7d.values
        tot = np.abs(act).sum()
        cw, cm = np.sign(g.pred_W2.values) * act / tot, np.sign(g.pred_M.values) * act / tot
        adv = cm - cw
        row = {"fold": f, "T": t, "DWD_W2": dwd(g.pred_W2, act), "DWD_M": dwd(g.pred_M, act),
               "DWD_A": dwd(g.pred_A, act), "DWD_R0": dwd(g.pred_R0, act),
               "M_minus_W2": float(adv.sum()), "sum_abs_actual": float(tot),
               "top_market_share_of_abs_actual": float(np.abs(act).max() / tot),
               "top_market_advantage": float(adv[np.argmax(np.abs(adv))]),
               "W2_sign_zero_markets": int((g.pred_W2 == 0).sum())}
        r = rec[(rec["T"] == t)]
        row["check_vs_record_W2"] = float(abs(row["DWD_W2"] - r[r.model == "W2_sealed"].dwd.iloc[0]))
        row["check_vs_record_M"] = float(abs(row["DWD_M"] - r[r.model == "M_sealed"].dwd.iloc[0]))
        ev = pd.DataFrame({"event_key": g.event_key.values, "adv": adv, "act": act}).groupby("event_key").sum()
        row["top_event"] = ev.adv.abs().idxmax()
        row["top_event_advantage"] = float(ev.adv.loc[row["top_event"]])
        per_cut.append(row)
        order = np.argsort(-np.abs(adv))[:5]
        for rank, i in enumerate(order):
            x = g.iloc[i]
            contributors.append({"fold": f, "T": t, "rank": rank + 1, "market_id": int(x.market_id), "event_key": x.event_key,
                                 "question": x.question, "advantage_M_minus_W2": float(adv[i]),
                                 "contrib_W2": float(cw[i]), "contrib_M": float(cm[i]),
                                 "all_wallet_net": float(x.net_10_7d), "cand_net": float(x.net_cand_10_7d),
                                 "cand_coverage_signed": float(x.net_cand_10_7d / x.net_10_7d) if x.net_10_7d else None,
                                 "pred_W2": float(x.pred_W2), "pred_M": float(x.pred_M), "n_cand_pairs": int(x.n_cand_pairs)})
        # leave-one-event-out on this cutoff's DWD advantage
        base = adv.sum()
        infl = []
        for e_key, e in ev.iterrows():
            keep = g.event_key.values != e_key
            t2 = np.abs(act[keep]).sum()
            if t2 == 0:
                continue
            a2 = ((np.sign(g.pred_M.values[keep]) - np.sign(g.pred_W2.values[keep])) * act[keep]).sum() / t2
            infl.append((e_key, a2 - base))
        infl.sort(key=lambda x: -abs(x[1]))
        loeo_dwd.append({"T": t, "advantage": float(base),
                         "top3_events_removal_change": [[k, round(float(v), 4)] for k, v in infl[:3]]})
        res.tick()
    pc = pd.DataFrame(per_cut)

    # leave-one-event-out on the registered pooled Spearman difference (opponents fixed as registered)
    cuts = [(t, g.event_key.values, g.pred_W2.values, g[f"pred_{REG_OPP[f]}"].values, g.net_10_7d.values)
            for (f, t), g in d.groupby(["fold", "Tstr"], sort=False)]
    base = np.mean([spearman(w, act) - spearman(o, act) for _, _, w, o, act in cuts])
    ev_mass = d.assign(a=d.net_10_7d.abs()).groupby("event_key").a.sum().sort_values(ascending=False)
    loeo = []
    for e_key in ev_mass.index[:300]:  # the 300 events carrying the most |actual| $ (all larger influences are here)
        diffs = []
        for t, evk, w, o, act in cuts:
            k = evk != e_key
            diffs.append(spearman(w[k], act[k]) - spearman(o[k], act[k]))
        loeo.append({"event_key": e_key, "abs_actual_usd": float(ev_mass[e_key]), "pooled_diff_without": float(np.mean(diffs)),
                     "change": float(np.mean(diffs) - base)})
        res.tick()
    loeo = pd.DataFrame(loeo).sort_values("change", key=np.abs, ascending=False)

    # raw-tape checks for the top 2 contributors per cutoff (and the reference market 4234 on 09-14)
    top = pd.DataFrame(contributors)
    check_keys = {(r.T, r.market_id) for r in top[top["rank"] <= 2].itertuples()} | {("2026-09-14", 4234)}
    tape = []
    c = db.connect()
    c.set_session(readonly=True)
    with c, c.cursor() as cur:
        cur.execute("SET TIME ZONE 'UTC'")
        for t, m in sorted(check_keys):
            x = pg_check(cur, int(m), t)
            panel = d[(d.Tstr == t) & (d.market_id == m)].iloc[0]
            x.update({"T": t, "market_id": int(m), "panel_net_10_7d": float(panel.net_10_7d),
                      "pg_minus_panel": float(x["taker_net_yes_ge10_pairs"] - panel.net_10_7d)})
            tape.append(x)
            res.tick()
    parquet_dup = None
    try:
        import duckdb
        parquet_dup = duckdb.sql(f"SELECT count(*) - count(DISTINCT id) FROM read_parquet('{(DATA / 'fills.parquet').as_posix()}')").fetchone()[0]
    except Exception as e:  # report, do not hide
        parquet_dup = f"error: {e!r}"

    write_json("dwd.json", {
        "what": "SS4 DWD decomposition, sealed run-1 W2 vs M (post-test diagnostic; full population, never filtered)",
        "per_cutoff": per_cut, "contributors_top5_per_cutoff": contributors, "loeo_dwd": loeo_dwd,
        "loeo_registered_spearman": {"base_pooled_diff": float(base), "events_tested": len(loeo),
                                     "events_in_test_period": int(d.event_key.nunique()),
                                     "top15": loeo.head(15).to_dict(orient="records"),
                                     "range_pooled_diff_without_one_event": [float(loeo.pooled_diff_without.min()),
                                                                             float(loeo.pooled_diff_without.max())]},
        "raw_tape_checks": tape, "fills_parquet_duplicate_ids": parquet_dup,
        "inputs_sha256": {f"run1/{f}_markets.parquet": sha256(RUN1 / f"{f}_markets.parquet") for f in TEST_FOLDS},
        "versions": versions(), "resources": res.record()})
    print(pc[["T", "DWD_W2", "DWD_M", "M_minus_W2", "top_market_share_of_abs_actual", "top_market_advantage",
              "check_vs_record_W2", "check_vs_record_M"]].round(4).to_string())
    print(loeo.head(8).to_string())
    print(json.dumps(tape, indent=1, default=str)[:6000])
    print("fills.parquet duplicate ids:", parquet_dup, res.record())


if __name__ == "__main__":
    main()
