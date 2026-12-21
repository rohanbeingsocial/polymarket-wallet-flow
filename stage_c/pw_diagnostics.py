"""How independent is each heavy wallet's training evidence? (2026-09-27 review, prereg change log item 9)

One hundred entries spread over many weeks and events say more than one hundred inside a few events.
Per fold, for the heavy wallets PW fits (>= 30 and >= 100 active entries over the history weeks plus the
fold's training weeks, the same count PersonalModels uses), the distinct weeks and distinct events those
active entries come from. Descriptive only; nothing is tuned on it.

    python pw_diagnostics.py      # -> reports/pw_diagnostics.json and a printed table
"""
import json

import corpus
import models
from corpus import CORPUS_DIR


def main():
    con = models.connect()
    out = {}
    for fold in ("may", "jun", "jul", "aug", "sep"):
        fit_c, cal_c, _ = models.fold_cutoffs(fold)
        cutoffs = corpus.history_cutoffs() + fit_c + cal_c
        files = [(corpus.HISTORY_DIR if c < corpus.FIRST_CUTOFF else CORPUS_DIR) / f"T={c.isoformat()}.parquet" for c in cutoffs]
        files = "[" + ", ".join(f"'{p.as_posix()}'" for p in files if p.exists()) + "]"
        con.execute(f"""CREATE OR REPLACE TEMP TABLE w AS
            SELECT wallet_id, count(*) AS entries, count(DISTINCT T) AS weeks,
                   count(DISTINCT coalesce(event_slug, CAST(market_id AS VARCHAR))) AS events
            FROM read_parquet({files}) WHERE NOT c_random AND active_taker_7d
            GROUP BY wallet_id HAVING count(*) >= 30""")
        out[fold] = {}
        for nmin in (30, 100):
            r = con.execute(f"""SELECT count(*),
                    quantile_cont(entries, 0.5), quantile_cont(weeks, [0.1, 0.5, 0.9]), quantile_cont(events, [0.1, 0.5, 0.9]),
                    avg(CASE WHEN weeks < 10 THEN 1 ELSE 0 END), avg(CASE WHEN events < 10 THEN 1 ELSE 0 END),
                    quantile_cont(entries::DOUBLE / events, 0.5)
                FROM w WHERE entries >= {nmin}""").fetchone()
            out[fold][f"n{nmin}"] = {"wallets": r[0], "median_entries": r[1], "weeks_p10_p50_p90": r[2],
                                     "events_p10_p50_p90": r[3], "share_under_10_weeks": round(r[4], 3),
                                     "share_under_10_events": round(r[5], 3), "median_entries_per_event": round(r[6], 2)}
            o = out[fold][f"n{nmin}"]
            print(f"{fold} N_min {nmin:>3}: {o['wallets']:>5} wallets, median {o['median_entries']:.0f} entries, "
                  f"weeks p10/50/90 {[round(x) for x in o['weeks_p10_p50_p90']]}, events p10/50/90 "
                  f"{[round(x) for x in o['events_p10_p50_p90']]}, <10 weeks {o['share_under_10_weeks']:.1%}, "
                  f"<10 events {o['share_under_10_events']:.1%}, median entries/event {o['median_entries_per_event']}",
                  flush=True)
    (models.DATA.parent / "reports" / "pw_diagnostics.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
