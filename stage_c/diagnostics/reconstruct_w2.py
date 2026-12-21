"""SS2: LABELLED DETERMINISTIC RECONSTRUCTION of W2's pair-level components.

No run archived pair-level predictions or fitted models (models.py keeps only market sums), and
run 1 (the sealed, registered W2) trained without a fixed row order or LightGBM's deterministic
mode, so its exact pair predictions cannot be recovered. This script refits ONLY W2 (entry
LightGBM + isotonic calibration, clipped signed-size LightGBM) per test fold with run 3's code and
settings (deterministic=True, force_col_wise=True, rows ordered T, market_id, wallet_id, LightGBM
num_threads=4 as in run3_final.sh), from the same training sample, and scores every candidate pair
of every test cutoff. Its market sums are checked against run 3's archived pred_W2 (expected: exact)
and compared with sealed run 1's (expected: close, not equal). Nothing in data/preds/ is written.

Per fold, writes under data/diagnostics/phase2/recon/:
  active_<fold>.parquet   every ACTIVE candidate pair (y = 1): T, market_id, wallet_id, p, e, net
  market_<fold>.parquet   per (T, market): recon W2 = sum p*e, sum p, pairs, and active-only sums
  calib_<fold>.json       entry calibration bins over ALL candidate pairs (count, sum p, actives, active |net| $)
  manifest.json           iterations vs run 3, clip bounds, verification, hashes, versions, resources

    python diagnostics/reconstruct_w2.py [--folds jun,jul,aug,sep]      (from stage_c/)
"""
import argparse
import gc
import json
import os

os.environ.setdefault("STAGE_C_DUCKDB_MEM", "1GB")     # models.connect() / corpus read these at import
os.environ.setdefault("STAGE_C_DUCKDB_THREADS", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

from common import OUT, RUN1, RUN3, Resources, sha256, spearman, versions  # noqa: E402
import models  # noqa: E402

REC = OUT / "recon"
REC.mkdir(parents=True, exist_ok=True)
LGB_THREADS = 4  # run 3 ran with STAGE_C_DUCKDB_THREADS=4, which models.py also passes to LightGBM
P_EDGES = np.array([0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0 + 1e-9])
res = Resources()


def load_train(con, cutoffs):
    cols = ", ".join(models.ALL + ["y", "net", "w"])
    cs = ", ".join(repr(c.isoformat()) for c in cutoffs)
    return con.execute(f"SELECT {cols} FROM read_parquet('{models.SAMPLE_XD.as_posix()}') WHERE T IN ({cs}) "
                       f"ORDER BY T, market_id, wallet_id").fetch_df()


def fit_w2(fit_df, cal_df):
    p_bin = dict(models.LGB_BIN, num_threads=LGB_THREADS)
    p_reg = dict(models.LGB_REG, num_threads=LGB_THREADS)
    a_fit, a_cal = fit_df[fit_df.y == 1], cal_df[cal_df.y == 1]
    lo, hi = np.quantile(a_fit.net.values, models.WINSOR)
    entry = models.fit_lgb(p_bin, fit_df[models.ALL], fit_df.y, fit_df.w, cal_df[models.ALL], cal_df.y, cal_df.w)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        entry.predict(cal_df[models.ALL]), cal_df.y, sample_weight=cal_df.w)
    size = models.fit_lgb(p_reg, a_fit[models.ALL], a_fit.net.clip(lo, hi), None,
                          a_cal[models.ALL], a_cal.net.clip(lo, hi), None)
    return entry, iso, size, (float(lo), float(hi))


def score(con, entry, iso, size, c):
    mk, act, bins = [], [], np.zeros((len(P_EDGES) - 1, 4))
    reader = con.execute(models.pair_sql([c], sample=False)).fetch_record_batch(models.BATCH)
    for batch in reader:
        d = batch.to_pandas()
        X = d[models.ALL]
        p = iso.predict(entry.predict(X))
        e = size.predict(X)
        y = d.y.values.astype(bool)
        net = d.net.values.astype(np.float64)
        pe = p * e
        g = pd.DataFrame({"market_id": d.market_id.values, "recon_W2": pe, "sum_p": p, "pairs": 1,
                          "pe_active": np.where(y, pe, 0.0), "e_active": np.where(y, e, 0.0),
                          "p_net_active": np.where(y, p * net, 0.0), "net_active": np.where(y, net, 0.0),
                          "n_active": y.astype(int)}).groupby("market_id").sum()
        mk.append(g)
        if y.any():
            act.append(pd.DataFrame({"market_id": d.market_id.values[y], "wallet_id": d.wallet_id.values[y],
                                     "p": p[y], "e": e[y], "net": net[y]}))
        b = np.clip(np.searchsorted(P_EDGES, p, side="right") - 1, 0, len(P_EDGES) - 2)
        bins[:, 0] += np.bincount(b, minlength=len(P_EDGES) - 1)
        bins[:, 1] += np.bincount(b, weights=p, minlength=len(P_EDGES) - 1)
        bins[:, 2] += np.bincount(b, weights=y.astype(float), minlength=len(P_EDGES) - 1)
        bins[:, 3] += np.bincount(b, weights=np.where(y, np.abs(net), 0.0), minlength=len(P_EDGES) - 1)
        res.tick()
        del d, X
    mk = pd.concat(mk).groupby(level=0).sum().reset_index()
    act = pd.concat(act, ignore_index=True) if act else pd.DataFrame()
    return mk, act, bins


def run(folds):
    manifest = {"what": "labelled deterministic reconstruction of W2 (run-3 settings); NOT the sealed run-1 predictions",
                "lgb_threads": LGB_THREADS, "duckdb_mem": os.environ["STAGE_C_DUCKDB_MEM"],
                "duckdb_threads": os.environ["STAGE_C_DUCKDB_THREADS"], "p_bin_edges": P_EDGES.tolist(), "folds": {}}
    mpath = REC / "manifest.json"
    if mpath.exists():
        manifest["folds"] = json.loads(mpath.read_text()).get("folds", {})
    for fold in folds:
        con = models.connect(False)
        fit_c, cal_c, test_c = models.fold_cutoffs(fold)
        fit_df, cal_df = load_train(con, fit_c), load_train(con, cal_c)
        res.tick()
        entry, iso, size, bounds = fit_w2(fit_df, cal_df)
        del fit_df, cal_df
        gc.collect()
        r3 = json.loads((RUN3 / f"{fold}_pairs.json").read_text())["train_stats"]
        r1 = json.loads((RUN1 / f"{fold}_pairs.json").read_text())["train_stats"]
        info = {"iters": {"w2_entry": entry.best_iteration, "w2_size": size.best_iteration},
                "iters_run3": {k: r3["iters"][k] for k in ("w2_entry", "w2_size")},
                "iters_run1": {k: r1["iters"][k] for k in ("w2_entry", "w2_size")},
                "clip_bounds": bounds, "clip_bounds_run1": r1["winsor_bounds"]}
        print(f"[{fold}] fitted: {info}", flush=True)
        mks, acts, calib = [], [], {}
        for c in test_c:
            mk, act, bins = score(con, entry, iso, size, c)
            mks.append(mk.assign(T=pd.Timestamp(c)))
            acts.append(act.assign(T=pd.Timestamp(c)))
            calib[c.isoformat()] = bins.tolist()
            print(f"[{fold}] {c}: {int(mk.pairs.sum()):,} pairs, {int(mk.n_active.sum()):,} active, rss {res.tick() / 2**20:.0f} MB", flush=True)
        con.close()
        mk = pd.concat(mks, ignore_index=True)
        act = pd.concat(acts, ignore_index=True)
        # verification against the archived market files (fail loudly on missing joins)
        arch3 = pd.read_parquet(RUN3 / f"{fold}_markets.parquet", columns=["T", "market_id", "pred_W2", "net_10_7d"])
        arch1 = pd.read_parquet(RUN1 / f"{fold}_markets.parquet", columns=["T", "market_id", "pred_W2"])
        arch3["T"] = pd.to_datetime(arch3["T"])
        arch1["T"] = pd.to_datetime(arch1["T"])
        mk["T"] = pd.to_datetime(mk["T"])
        full = arch3.merge(arch1.rename(columns={"pred_W2": "pred_W2_run1"}), on=["T", "market_id"], validate="one_to_one")
        full = full.merge(mk, on=["T", "market_id"], how="left", validate="one_to_one")
        # a market with no candidate pair has no scored rows: its W2 is 0 by construction (models.py fills 0)
        nocand = full.recon_W2.isna()
        if (full.loc[nocand, "pred_W2"] != 0).any():
            raise SystemExit(f"[{fold}] market missing from the reconstruction has a non-zero archived W2")
        full["recon_W2"] = full.recon_W2.fillna(0.0)
        per = []
        for t, g in full.groupby("T"):
            per.append({"T": t.date().isoformat(),
                        "max_abs_recon_minus_run3": float((g.recon_W2 - g.pred_W2).abs().max()),
                        "spearman_recon_vs_target": spearman(g.recon_W2, g.net_10_7d),
                        "spearman_run3_vs_target": spearman(g.pred_W2, g.net_10_7d),
                        "spearman_run1_vs_target": spearman(g.pred_W2_run1, g.net_10_7d),
                        "spearman_recon_vs_run1_pred": spearman(g.recon_W2, g.pred_W2_run1),
                        "median_abs_recon_minus_run1": float((g.recon_W2 - g.pred_W2_run1).abs().median()),
                        "max_abs_recon_minus_run1": float((g.recon_W2 - g.pred_W2_run1).abs().max())})
        info["verification"] = per
        info["markets_without_scored_pairs"] = int(nocand.sum())
        mk.to_parquet(REC / f"market_{fold}.parquet", index=False)
        act.to_parquet(REC / f"active_{fold}.parquet", index=False)
        (REC / f"calib_{fold}.json").write_text(json.dumps(calib))
        manifest["folds"][fold] = info
        manifest["inputs_sha256"] = {"train_sample_xd.parquet": sha256(models.SAMPLE_XD),
                                     "market_panel.parquet": sha256(models.PANEL)}
        manifest["versions"] = versions()
        manifest["resources"] = res.record()
        mpath.write_text(json.dumps(manifest, indent=1, default=str))
        print(f"[{fold}] verification: max |recon - run3| {max(v['max_abs_recon_minus_run3'] for v in per):.3g}; "
              f"{res.record()}", flush=True)
        del mk, act, full
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="jun,jul,aug,sep")
    run([f.strip() for f in ap.parse_args().folds.split(",")])
