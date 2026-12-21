"""Checks for the W2X / PWX additions to models.py (reports/phase2_prereg.md SS8). Small in memory.

1. PW is unchanged: the refactored PersonalModels.predict gives the same PW grid and p_PW as the
   code run 2 used (data/tmp/run2_code/models.py), on random coefficients and rows.
2. PWX blending: with the extra 6 coefficients zero and the first 12 equal to PW's, and W2X equal to
   W2, the PWX grid equals the PW grid; a wallet without a personal model gets W2X exactly.
3. The XD join adds columns without adding rows, and carries the feature values of (T, wallet).
4. Models(xd=True) fits and predicts on synthetic rows; Models(xd=False) has no W2X output.

    python test_models_xd.py
"""
import importlib.util
from datetime import date

import duckdb
import numpy as np
import pandas as pd

import corpus
import models
from corpus import CORPUS_DIR, TMP_DIR

rng = np.random.default_rng(7)
OLD = TMP_DIR / "run2_code" / "models.py"


def random_rows(n, ids):
    d = pd.DataFrame({f: rng.normal(size=n).astype("float32") for f in models.ALL + models.XD})
    for f in ("c_market", "c_event", "c_series", "c_topic"):
        d[f] = rng.integers(0, 2, n).astype("float32")
    for f in models.PWX_ACT + ["pair_fills_in_market", "mkt_taker_usd_7d", "fills_7d", "usd_7d",  # counts/$ are >= 0
                               "usd_90d", "fills_90d", "days_since_last_fill", "mkt_traders_7d"]:
        d[f] = np.abs(d[f]) * 50
    d.loc[rng.random(n) < 0.2, models.PWX_ACT] = np.nan  # wallets without cross-market data
    d.loc[rng.random(n) < 0.1, "pair_days_since_last_fill"] = np.nan
    d["wallet_id"] = rng.choice(np.concatenate([ids, ids.max() + 1 + np.arange(20)]), n)
    return d


def personal(cls_models, xd, ids, E=12, S=6):
    pm = cls_models.PersonalModels(xd) if xd else cls_models.PersonalModels()
    k = len(ids)
    pm.ids, pm.n, pm.lo, pm.hi = ids, rng.integers(0, 300, k).astype(float), -500.0, 800.0
    pm.e_coef, pm.e_mean, pm.e_sd = rng.normal(size=(k, E)), rng.normal(size=(k, E)), rng.uniform(0.5, 2, (k, E))
    pm.e_icpt, pm.e_ok = rng.normal(size=k), rng.random(k) < 0.8
    pm.s_coef, pm.s_mean, pm.s_sd = rng.normal(size=(k, S)) * 100, rng.normal(size=(k, S)), rng.uniform(0.5, 2, (k, S))
    pm.s_icpt, pm.s_ok = rng.normal(size=k) * 50, rng.random(k) < 0.6
    return pm


def test_pw_unchanged_and_pwx_blend():
    spec = importlib.util.spec_from_file_location("models_run2", OLD)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    ids = np.sort(rng.choice(100_000, 60, replace=False)).astype(np.int64)
    d = random_rows(5000, ids)
    p_w2, e_w2 = rng.uniform(0, 0.3, len(d)), rng.normal(size=len(d)) * 200

    new_pm = personal(models, True, ids)
    old_pm = old.PersonalModels()
    for a in ("ids", "n", "lo", "hi", "e_coef", "e_mean", "e_sd", "e_icpt", "e_ok", "s_coef", "s_mean", "s_sd", "s_icpt", "s_ok"):
        setattr(old_pm, a, getattr(new_pm, a))
    X = 12 + len(models.PWX_ACT)
    new_pm.x_coef = np.hstack([new_pm.e_coef, np.zeros((len(ids), X - 12))])
    new_pm.x_mean = np.hstack([new_pm.e_mean, rng.normal(size=(len(ids), X - 12))])
    new_pm.x_sd = np.hstack([new_pm.e_sd, np.ones((len(ids), X - 12))])
    new_pm.x_icpt = new_pm.e_icpt.copy()

    out_old, p_old = old_pm.predict(d, p_w2, e_w2)
    out_new, pp = new_pm.predict(d, p_w2, e_w2, p_w2, e_w2)
    pw_cols = sorted(c for c in out_new if c.startswith("pred_PW_"))
    assert pw_cols == sorted(out_old), (pw_cols, sorted(out_old))
    for c in pw_cols:
        assert np.array_equal(out_new[c], out_old[c]), c
    assert np.array_equal(pp["p_PW"], p_old)
    for c in pw_cols:
        assert np.allclose(out_new[c.replace("pred_PW_", "pred_PWX_")], out_new[c], rtol=1e-12, atol=1e-9), c
    assert np.allclose(pp["p_PWX"], pp["p_PW"])

    # a different W2X base: wallets without a personal model (or below N_min) get W2X unchanged
    p_x2, e_x2 = rng.uniform(0, 0.3, len(d)), rng.normal(size=len(d)) * 200
    out_x, pp_x = new_pm.predict(d, p_w2, e_w2, p_x2, e_x2)
    outside = ~np.isin(d.wallet_id.values, ids)
    for c in out_x:
        if c.startswith("pred_PWX_"):
            assert np.allclose(out_x[c][outside], (p_x2 * e_x2)[outside]), c
        else:
            assert np.array_equal(out_x[c], out_new[c]), c  # PW never looks at W2X
    assert np.array_equal(pp_x["p_PWX"][outside], p_x2[outside])
    print(f"ok 1-2: PW grid identical to run 2's code on {len(d):,} rows ({len(pw_cols)} settings); PWX blends on W2X")


def test_xd_join():
    c = date(2026, 5, 4)
    con = models.connect()
    base_sql = f"SELECT * FROM ({models.pair_sql([c], sample=False)}) WHERE wallet_id % 97 = 0"
    base = con.execute(base_sql).fetch_df()
    wallets = np.sort(base.wallet_id.unique())
    have = wallets[: len(wallets) // 2]  # half the wallets have cross-market rows at T
    feats = pd.DataFrame({"T": [c] * len(have), "wallet_id": have.astype("int32")})
    for f in models.XD:
        feats[f] = rng.normal(size=len(have))
    other_T = feats.assign(T=date(2026, 4, 27))  # a different week must never match
    for f in models.XD:
        other_T[f] = 9999.0
    path = TMP_DIR / "test_xd_features.parquet"
    pd.concat([feats, other_T]).to_parquet(path, index=False)
    saved = models.XD_FEATS
    models.XD_FEATS = path
    try:
        con_x = models.connect(xd=True)
        got = con_x.execute(f"SELECT * FROM ({models.pair_sql([c], sample=False, xd=True)}) WHERE wallet_id % 97 = 0").fetch_df()
        # eligibility: wallets outside the fold's heavy set get missing XD even when downloaded
        elig = have[: len(have) // 2]
        models.restrict_xd(con_x, elig)
        got_e = con_x.execute(f"SELECT * FROM ({models.pair_sql([c], sample=False, xd=True)}) WHERE wallet_id % 97 = 0").fetch_df()
        assert len(got_e) == len(got)
        out_e = ~got_e.wallet_id.isin(elig)
        assert got_e.loc[out_e, models.XD].isna().all().all()
        assert got_e.loc[~out_e, "xd_fills_90d"].notna().all() and (~out_e).any()
    finally:
        models.XD_FEATS = saved
        path.unlink(missing_ok=True)
    assert len(got) == len(base), (len(got), len(base))
    key = ["T", "market_id", "wallet_id"]
    got = got.sort_values(key).reset_index(drop=True)
    base = base.sort_values(key).reset_index(drop=True)
    for f in models.ALL + ["y", "net"]:
        assert got[f].equals(base[f]), f
    m = got.merge(feats.rename(columns={f: f + "_exp" for f in models.XD}).assign(T=pd.Timestamp(c)),
                  on=["T", "wallet_id"], how="left")
    for f in models.XD:
        e = m[f + "_exp"].astype("float32").values
        assert np.array_equal(np.isnan(m[f].values), np.isnan(e)), f
        ok = ~np.isnan(e)
        assert np.allclose(m[f].values[ok], e[ok]), f
    assert not (got[models.XD] == 9999.0).any().any()
    print(f"ok 3: XD join on {len(got):,} rows of {c}: no rows added, values match, other weeks ignored, "
          f"{np.isin(got.wallet_id, have).mean():.0%} of rows carry XD")


def test_fit_predict():
    n = 12_000
    ids = np.arange(1000, dtype=np.int64)
    fit_df, cal_df = random_rows(n, ids), random_rows(n // 3, ids)
    for d in (fit_df, cal_df):
        logit = -3 + 1.2 * d.c_market + 0.8 * np.nan_to_num(d.xd_fills_7d / 50)
        d["y"] = (rng.random(len(d)) < 1 / (1 + np.exp(-logit))).astype(np.int8)
        d["w"] = 1.0
        d["net"] = rng.normal(size=len(d)) * 100
        d["mkt_tag_code"] = rng.integers(0, 5, len(d)).astype("float32")
    mk = lambda k: pd.DataFrame({f: rng.normal(size=k).astype("float32") for f in models.MARKET}).assign(  # noqa: E731
        mkt_tag_code=lambda x: rng.integers(0, 5, k).astype("float32"), net_10_7d=rng.normal(size=k) * 1000)
    m_x = models.Models(xd=True).fit(fit_df, cal_df, mk(3000), mk(1000))
    m_0 = models.Models().fit(fit_df, cal_df, mk(3000), mk(1000))
    test = random_rows(3000, ids)
    mk_x, pp_x = m_x.predict_pairs(test)
    mk_0, pp_0 = m_0.predict_pairs(test)
    assert {"pred_W2X", "exp_active_W2X"} <= set(mk_x) and "pred_W2X" not in mk_0
    assert {"p_W2X", "p_PWX"} <= set(pp_x) and "p_W2X" not in pp_0
    assert set(models.ENTRY_SCORES) <= set(pp_0) and set(models.ENTRY_SCORES + models.XD_SCORES) <= set(pp_x)
    assert np.array_equal(pp_x["p_PWX"], pp_x["p_W2X"])  # no personal models attached
    assert all(np.isfinite(v).all() for v in mk_x.values())
    imp = dict(m_x.importance())
    xd_gain = sum(g for f, g in imp["w2x_entry"] if f in models.XD)
    print(f"ok 4: W2X fits ({m_x.stats['iters']}); XD features take {xd_gain:.0%} of the top-15 entry gain "
          f"on synthetic rows where xd_fills_7d drives entry")


if __name__ == "__main__":
    assert OLD.exists(), f"{OLD}: run 2's frozen copy of models.py"
    assert (CORPUS_DIR / "T=2026-05-04.parquet").exists()
    test_pw_unchanged_and_pwx_blend()
    test_fit_predict()
    test_xd_join()
    print("ALL OK")
