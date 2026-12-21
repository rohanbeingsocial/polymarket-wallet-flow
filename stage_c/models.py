"""Phase-2 models and market-level predictions, exactly as fixed in reports/phase2_prereg.md.

For one fold: fit every model on the fold's training cutoffs (the last 4 held out for early
stopping and isotonic calibration), score every candidate pair of every test cutoff in batches,
and sum to market level. Writes
  data/preds/<fold>_markets.parquet  one row per (test cutoff, open market): actuals + one
                                     prediction column per model (pred_R0 .. pred_W2d)
  data/preds/<fold>_pairs.json       entry / direction metrics per test cutoff, training stats,
                                     feature importance
evaluate.py turns these into the flow metrics and bootstrap CIs.

    python market_panel.py                      # prerequisite: data/market_panel.parquet
    python models.py --build-sample             # once: data/train_sample.parquet
    python models.py --fold may                 # design fold
    python models.py --fold jun,jul,aug,sep     # test folds, settings frozen
    python models.py --build-sample --xd        # run 3: data/train_sample_xd.parquet (needs crossdomain features)
    python models.py --fold may --xd            # run 3 adds W2X and PWX (reports/phase2_prereg.md SS8)

Memory: training keeps every active candidate pair plus a fixed 1% hash sample of inactive ones
(weight 100), ~2-3M rows as float32. Test cutoffs are streamed 400k rows at a time, and the entry
metrics are accumulated per batch (StreamMetrics), so scoring memory does not grow with the cutoff;
peak process RSS per test cutoff is logged (peak_rss_mb).
"""
import argparse
import gc
import hashlib
import json
import sys
import time
from datetime import date, timedelta

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

import corpus
import crossdomain_features
from corpus import CORPUS_DIR, DATA, TMP_DIR

PANEL = DATA / "market_panel.parquet"
SAMPLE = DATA / "train_sample.parquet"  # every cutoff's training rows, extracted once (--build-sample)
SAMPLE_XD = DATA / "train_sample_xd.parquet"  # the same rows plus wallet_id and the XD features (--build-sample --xd)
PRED_DIR = DATA / "preds"
RUN2_DIR = PRED_DIR / "run2_pw"  # run 2 (the registered PW test) must be moved here before run 3 overwrites preds/
FOLDS = {"may": date(2026, 5, 1), "jun": date(2026, 6, 1), "jul": date(2026, 7, 1),
         "aug": date(2026, 8, 1), "sep": date(2026, 9, 1)}
N_CALIB = 4          # last training cutoffs held out for early stopping + isotonic calibration
NEG_PCT = 1          # keep hash % 100 < NEG_PCT of inactive candidate pairs, weight 100 / NEG_PCT
WINSOR = (0.005, 0.995)
SEED = 20260926
BATCH = 400_000

WALLET = ["fills_7d", "fills_30d", "fills_90d", "markets_7d", "markets_30d", "markets_90d", "usd_7d", "usd_30d",
          "usd_90d", "days_since_last_fill", "tenure_days", "maker_share", "yes_share", "favorite_share",
          "avg_entry_price", "median_fill_usd", "p90_fill_usd", "wallet_fed_lean", "resolved_markets", "win_rate",
          "edge_per_bet"]
PAIR = ["c_market", "c_event", "c_series", "c_topic", "pair_cum_flow_yes_usd", "pair_cum_taker_flow_yes_usd",
        "pair_fills_in_market", "pair_days_since_last_fill", "pair_event_sibling_net_yes_usd",
        "pair_event_sibling_fills", "pair_series_sibling_net_yes_usd", "pair_series_sibling_fills",
        "pair_topic_share", "pair_price_fit"]
MKT_NUM = ["mkt_last_price", "mkt_price_chg_24h", "mkt_price_chg_7d", "mkt_taker_usd_24h", "mkt_taker_usd_7d",
           "mkt_traders_7d", "mkt_days_since_start", "mkt_days_to_end", "mkt_markets_in_event", "mkt_neg_risk",
           "mkt_fee_rate", "mkt_fed_dir"]
PREV = ["net_10_prev_7d", "gross_10_prev_7d", "net_10_prev_24h", "gross_10_prev_24h"]
MARKET = MKT_NUM + PREV + ["mkt_tag_code"]
ALL = WALLET + PAIR + MARKET
CAT = ["mkt_tag_code"]

# PW, the per-wallet hybrid (reports/phase2_prereg.md SS8)
PW_NMIN = (30, 100)   # grid: entries a wallet needs in training to get its own model
PW_K = (10, 30, 100)  # grid: blend weight lambda = n / (n + k)
PW_NEG_RATIO = 20     # inactive rows kept per wallet: up to 20 per active row (at least PW_NEG_MIN), weighted back
PW_NEG_MIN = 200
PW_MIN_SIZE_ROWS = 10  # active rows a wallet needs for its own size model
PW_CHUNK = 600         # wallets per extraction query (bounds memory)
PW_Z = 5.0             # standardised personal features are clipped to +-PW_Z: a feature nearly constant in a
                       # wallet's training rows must not explode on a new value at scoring time
PW_RAW = ["c_market", "c_event", "c_series", "c_topic", "pair_fills_in_market", "pair_days_since_last_fill",
          "mkt_taker_usd_7d", "mkt_traders_7d", "mkt_days_to_end", "mkt_last_price", "fills_7d", "usd_7d",
          "pair_cum_taker_flow_yes_usd", "pair_series_sibling_net_yes_usd", "pair_event_sibling_net_yes_usd",
          "mkt_price_chg_7d", "wallet_fed_lean", "mkt_fed_dir"]

# W2X / PWX: cross-market wallet history (reports/phase2_prereg.md SS8), point-in-time per (T, wallet)
XD = crossdomain_features.XD_FEATURES
XD_FEATS = crossdomain_features.OUT
PWX_ACT = ["xd_fills_7d", "xd_fills_30d", "xd_usd_7d", "xd_usd_30d", "xd_days_active_30d", "xd_nonfin_fills_7d"]

LGB_BIN = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED,
               num_threads=corpus.DUCKDB_THREADS,
               # run 3 on (2026-09-27 review): LightGBM's documented settings for repeatable CPU training.
               # Runs 1-2 had neither; they stay as registered, each compared only within its own run.
               deterministic=True, force_col_wise=True)
LGB_REG = dict(LGB_BIN, objective="regression")
LGB_MKT = dict(LGB_REG, num_leaves=31, min_data_in_leaf=50)


def month_end(d):
    return date(d.year + d.month // 12, d.month % 12 + 1, 1)


def fold_cutoffs(fold):
    start = FOLDS[fold]
    have = [c for c in corpus.cutoffs() if (CORPUS_DIR / f"T={c.isoformat()}.parquet").exists()]
    test = [c for c in have if start <= c < month_end(start)]
    train = [c for c in have if c + timedelta(days=7) <= start]  # label window ends before the test month
    return train[:-N_CALIB], train[-N_CALIB:], test


def connect(xd=False):
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{corpus.DUCKDB_MEM}'")
    con.execute(f"PRAGMA threads={corpus.DUCKDB_THREADS}")
    con.execute(f"PRAGMA temp_directory='{TMP_DIR.as_posix()}'")
    con.execute(f"CREATE VIEW panel AS SELECT * FROM read_parquet('{PANEL.as_posix()}')")
    if xd:
        con.execute(f"CREATE VIEW xd AS SELECT * FROM read_parquet('{XD_FEATS.as_posix()}')")
        dup = con.execute("SELECT count(*) - count(DISTINCT (T, wallet_id)) FROM xd").fetchone()[0]
        assert dup == 0, f"{XD_FEATS}: {dup} duplicate (T, wallet_id) rows would duplicate candidate pairs"
    # Fixed tag vocabulary (codes only; no labels involved), so every fold uses the same codes.
    con.execute("""CREATE TABLE tags AS SELECT tag, (row_number() OVER (ORDER BY tag) - 1) AS code
                   FROM (SELECT DISTINCT primary_tag AS tag FROM panel WHERE primary_tag IS NOT NULL)""")
    return con


def files_sql(cutoffs):
    return "[" + ", ".join(f"'{(CORPUS_DIR / f'T={c.isoformat()}.parquet').as_posix()}'" for c in cutoffs) + "]"


def pair_sql(cutoffs, sample, xd=False):
    cols = [f"CAST(c.{f} AS FLOAT) AS {f}" for f in WALLET + PAIR + MKT_NUM]
    cols += [f"CAST(p.{f} AS FLOAT) AS {f}" for f in PREV]
    cols += ["CAST(coalesce(tg.code, -1) AS FLOAT) AS mkt_tag_code"]
    xd_join = ""
    if xd:  # wallets never downloaded, or with no fill before T, get missing values
        cols += [f"CAST(x.{f} AS FLOAT) AS {f}" for f in XD]
        xd_join = "LEFT JOIN xd x ON x.T = c.T AND x.wallet_id = c.wallet_id"
    where = "NOT c.c_random"
    weight = "1.0"
    if sample:
        where += f" AND (c.active_taker_7d OR hash(c.wallet_id, c.market_id, c.T) % 100 < {NEG_PCT})"
        weight = f"CASE WHEN c.active_taker_7d THEN 1.0 ELSE {100.0 / NEG_PCT} END"
    return f"""
        SELECT c.T, c.market_id, c.wallet_id, {", ".join(cols)},
               CAST(c.active_taker_7d AS TINYINT) AS y, c.taker_net_yes_usd_7d AS net, {weight} AS w,
               (hash(c.wallet_id, c.market_id) % 1000003) AS tiebreak
        FROM read_parquet({files_sql(cutoffs)}) c
        JOIN panel p ON p.T = c.T AND p.market_id = c.market_id
        LEFT JOIN tags tg ON tg.tag = p.primary_tag
        {xd_join}
        WHERE {where}
    """


def market_sql(cutoffs):
    cs = ", ".join(f"DATE '{c.isoformat()}'" for c in cutoffs)
    cols = [f"CAST(p.{f} AS FLOAT) AS {f}" for f in MKT_NUM + PREV]
    return f"""
        SELECT p.T, p.market_id, p.event_key, {", ".join(cols)}, CAST(coalesce(tg.code, -1) AS FLOAT) AS mkt_tag_code,
               p.net_10_7d, p.gross_10_7d, p.sub10_gross_7d, p.net_10_24h, p.net_cand_10_7d, p.gross_cand_10_7d,
               p.net_cand_10_24h, p.n_cand_pairs, p.has_corpus_rows
        FROM panel p LEFT JOIN tags tg ON tg.tag = p.primary_tag
        WHERE p.T IN ({cs})
        ORDER BY p.T, p.market_id
    """


# ---------------------------------------------------------------------------------------------
def fit_lgb(params, Xf, yf, wf, Xc, yc, wc):
    cat = [c for c in CAT if c in Xf.columns]
    dtr = lgb.Dataset(Xf, yf, weight=wf, categorical_feature=cat, free_raw_data=True)
    dva = lgb.Dataset(Xc, yc, weight=wc, categorical_feature=cat, reference=dtr)
    return lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def simple_entry_X(d):
    return pd.DataFrame({
        "log_usd_90d": np.log1p(d.usd_90d.fillna(0)), "log_fills_90d": np.log1p(d.fills_90d.fillna(0)),
        "log_days_since": np.log1p(d.days_since_last_fill.fillna(365)), "maker_share": d.maker_share.fillna(0.5),
        "c_market": d.c_market, "c_event": d.c_event, "c_series": d.c_series, "c_topic": d.c_topic,
        "log_pair_fills": np.log1p(d.pair_fills_in_market.fillna(0)),
        "log_mkt_taker_7d": np.log1p(d.mkt_taker_usd_7d.fillna(0)), "log_mkt_traders": np.log1p(d.mkt_traders_7d.fillna(0)),
        "log_days_to_end": np.log1p(d.mkt_days_to_end.clip(lower=0).fillna(365)),
    }).astype("float32")


def simple_size_X(d):
    return pd.DataFrame({
        "pair_dir": signed_log(d.pair_cum_taker_flow_yes_usd.fillna(0)),
        "series_dir": signed_log(d.pair_series_sibling_net_yes_usd.fillna(0)),
        "event_dir": signed_log(d.pair_event_sibling_net_yes_usd.fillna(0)),
        "yes_habit": 2 * d.yes_share.fillna(0.5) - 1, "mkt_prev_net": signed_log(d.net_10_prev_7d.fillna(0)),
        "price_chg_7d": d.mkt_price_chg_7d.fillna(0), "price_centered": d.mkt_last_price.fillna(0.5) - 0.5,
        "fed_align": d.wallet_fed_lean.fillna(0) * d.mkt_fed_dir.fillna(0),
    }).astype("float32")


def rule_state(d):
    return (8 * d.c_market.fillna(0) + 4 * d.c_event.fillna(0) + 2 * d.c_series.fillna(0) + d.c_topic.fillna(0)).astype(int).values


def rule_dir(d):
    """Prior direction: the pair's own taker flow, else same-series, else same-event sibling, else the
    wallet's YES habit. 0 when none of them says anything."""
    out = np.sign(d.pair_cum_taker_flow_yes_usd.fillna(0).values)
    for alt in (np.sign(d.pair_series_sibling_net_yes_usd.fillna(0).values),
                np.sign(d.pair_event_sibling_net_yes_usd.fillna(0).values),
                np.sign(d.yes_share.fillna(0.5).values - 0.5)):
        out = np.where(out == 0, alt, out)
    return out


def freq_table(keys, y, w, prior_n=20):
    """Weighted frequency of y per key, shrunk toward the overall mean with prior_n pseudo-rows."""
    df = pd.DataFrame({"k": keys, "yw": y * w, "w": w})
    g = df.groupby("k")[["yw", "w"]].sum()
    overall = df.yw.sum() / df.w.sum()
    return ((g.yw + prior_n * overall) / (g.w + prior_n)).to_dict(), overall


def lookup(table, default, keys):
    return np.array([table.get(k, default) for k in keys], dtype="float64")


# ---------------------------------------------------------------------------------------------
class Models:
    """Everything fitted for one fold. predict(df) returns per-pair predictions for all models."""

    def __init__(self, xd=False):
        self.xd, self.pw = xd, None

    def fit(self, fit_df, cal_df, mkt_fit, mkt_cal):
        st = {}
        t0 = time.time()
        a_fit, a_cal = fit_df[fit_df.y == 1], cal_df[cal_df.y == 1]
        self.lo, self.hi = np.quantile(a_fit.net.values, WINSOR)
        clip = lambda s: s.clip(self.lo, self.hi)  # noqa: E731
        st["winsor_bounds"] = [float(self.lo), float(self.hi)]
        st["rows_fit"], st["rows_cal"], st["actives_fit"], st["actives_cal"] = len(fit_df), len(cal_df), len(a_fit), len(a_cal)

        # W2: LightGBM entry (isotonic-calibrated) x size. Xf/Xc are built once and shared: each
        # fit_df[ALL] is a full copy, and the late folds have ~4M training rows.
        Xf, Xc = fit_df[ALL], cal_df[ALL]
        self.w2_entry = fit_lgb(LGB_BIN, Xf, fit_df.y, fit_df.w, Xc, cal_df.y, cal_df.w)
        self.w2_iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            self.w2_entry.predict(Xc), cal_df.y, sample_weight=cal_df.w)
        self.w2_size = fit_lgb(LGB_REG, a_fit[ALL], clip(a_fit.net), None, a_cal[ALL], clip(a_cal.net), None)
        # W2d: direct signed-net regression over all candidate pairs (thresholded target: 0 unless active)
        self.w2d = fit_lgb(LGB_REG, Xf, clip(fit_df.net * fit_df.y), fit_df.w,
                           Xc, clip(cal_df.net * cal_df.y), cal_df.w)
        del Xf, Xc
        st["iters"] = {"w2_entry": self.w2_entry.best_iteration, "w2_size": self.w2_size.best_iteration,
                       "w2d": self.w2d.best_iteration}
        if self.xd:
            # W2X: W2's pipeline and settings, plus the cross-market wallet features
            Xf, Xc = fit_df[ALL + XD], cal_df[ALL + XD]
            self.w2x_entry = fit_lgb(LGB_BIN, Xf, fit_df.y, fit_df.w, Xc, cal_df.y, cal_df.w)
            self.w2x_iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
                self.w2x_entry.predict(Xc), cal_df.y, sample_weight=cal_df.w)
            del Xf, Xc
            self.w2x_size = fit_lgb(LGB_REG, a_fit[ALL + XD], clip(a_fit.net), None, a_cal[ALL + XD], clip(a_cal.net), None)
            st["iters"].update({"w2x_entry": self.w2x_entry.best_iteration, "w2x_size": self.w2x_size.best_iteration})
            st["xd_coverage"] = {"fit_rows_with_xd": float(fit_df.xd_fills_90d.notna().mean()),
                                 "fit_actives_with_xd": float(a_fit.xd_fills_90d.notna().mean())}
        # A: the same pipeline retrained on market features only (SS5 ablation)
        self.a_entry = fit_lgb(LGB_BIN, fit_df[MARKET], fit_df.y, fit_df.w, cal_df[MARKET], cal_df.y, cal_df.w)
        self.a_iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            self.a_entry.predict(cal_df[MARKET]), cal_df.y, sample_weight=cal_df.w)
        self.a_size = fit_lgb(LGB_REG, a_fit[MARKET], clip(a_fit.net), None, a_cal[MARKET], clip(a_cal.net), None)
        st["iters"].update({"a_entry": self.a_entry.best_iteration, "a_size": self.a_size.best_iteration})

        # W1: logistic entry + ridge size on a handful of scaled features
        Xe = simple_entry_X(fit_df)
        self.w1_esc = StandardScaler().fit(Xe)
        self.w1_entry = LogisticRegression(C=1.0, max_iter=300).fit(self.w1_esc.transform(Xe), fit_df.y, sample_weight=fit_df.w)
        self.w1_iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            self.w1_entry.predict_proba(self.w1_esc.transform(simple_entry_X(cal_df)))[:, 1], cal_df.y, sample_weight=cal_df.w)
        Xs = simple_size_X(a_fit)
        self.w1_ssc = StandardScaler().fit(Xs)
        self.w1_size = Ridge(alpha=1.0).fit(self.w1_ssc.transform(Xs), clip(a_fit.net))

        # R1: rule tables from training frequencies (fit + calibration weeks; nothing is tuned on them).
        # Only the columns the rules read are stacked: stacking whole frames was the fold's memory peak
        # (the aug fit was killed there); same values in the same order, so the tables are unchanged.
        r1_cols = ["y", "w", "net", "c_market", "c_event", "c_series", "c_topic", "pair_cum_taker_flow_yes_usd",
                   "pair_series_sibling_net_yes_usd", "pair_event_sibling_net_yes_usd", "yes_share"]
        both = pd.concat([fit_df[r1_cols], cal_df[r1_cols]], ignore_index=True)
        ab = both[both.y == 1]
        self.r1_rate, self.r1_rate0 = freq_table(rule_state(both), both.y.values.astype(float), both.w.values)
        dir_ab = rule_dir(ab)
        self.r1_k, self.r1_k0 = freq_table(rule_state(ab), (clip(ab.net).values * dir_ab), np.ones(len(ab)))
        # the "traded this event before" entry rule (ML_PLAN.md SS6 entry bar)
        ev = (both.c_market.fillna(0) + both.c_event.fillna(0) > 0).astype(int).values
        self.r_event, self.r_event0 = freq_table(ev, both.y.values.astype(float), both.w.values)
        del both, ab

        # Direction (ML_PLAN.md SS6 direction bar; diagnostic, not used in aggregation)
        d_fit, d_cal = a_fit[a_fit.net.abs() >= 10], a_cal[a_cal.net.abs() >= 10]
        self.dir_lgb = fit_lgb(LGB_BIN, d_fit[ALL], (d_fit.net > 0).astype(int), None,
                               d_cal[ALL], (d_cal.net > 0).astype(int), None)
        d_both = pd.concat([d_fit, d_cal])
        yes = (d_both.net > 0).astype(float).values
        ones = np.ones(len(d_both))
        self.dir_prior, self.dir_prior0 = freq_table(rule_dir(d_both), yes, ones)
        self.dir_habit, self.dir_habit0 = freq_table(np.floor(d_both.yes_share.fillna(0.5).values * 10).clip(0, 9), yes, ones)
        self.dir_fav, self.dir_fav0 = freq_table((d_both.mkt_last_price.fillna(0.5).values > 0.5).astype(int), yes, ones)

        # M: market-only LightGBM on the all-wallet market target
        mlo, mhi = np.quantile(mkt_fit.net_10_7d.values, WINSOR)
        self.m_bounds = (mlo, mhi)
        self.m = fit_lgb(LGB_MKT, mkt_fit[MARKET], mkt_fit.net_10_7d.clip(mlo, mhi), None,
                         mkt_cal[MARKET], mkt_cal.net_10_7d.clip(mlo, mhi), None)
        st["iters"]["m"] = self.m.best_iteration
        st["fit_seconds"] = round(time.time() - t0, 1)
        self.stats = st
        return self

    def predict_pairs(self, d):
        p_w2 = self.w2_iso.predict(self.w2_entry.predict(d[ALL]))
        e_w2 = self.w2_size.predict(d[ALL])
        p_a = self.a_iso.predict(self.a_entry.predict(d[MARKET]))
        e_a = self.a_size.predict(d[MARKET])
        p_w1 = self.w1_iso.predict(self.w1_entry.predict_proba(self.w1_esc.transform(simple_entry_X(d)))[:, 1])
        e_w1 = self.w1_size.predict(self.w1_ssc.transform(simple_size_X(d)))
        stt, dr = rule_state(d), rule_dir(d)
        p_r1 = lookup(self.r1_rate, self.r1_rate0, stt)
        k_r1 = lookup(self.r1_k, self.r1_k0, stt)
        ev = (d.c_market.fillna(0) + d.c_event.fillna(0) > 0).astype(int).values
        mk = {"pred_W2": p_w2 * e_w2, "pred_W2d": self.w2d.predict(d[ALL]), "pred_A": p_a * e_a,
              "pred_W1": p_w1 * e_w1, "pred_R1": p_r1 * k_r1 * dr,
              "exp_active_W2": p_w2, "exp_active_A": p_a}
        pp = {"p_W2": p_w2, "p_W1": p_w1, "p_A": p_a, "p_R1": p_r1,
              "p_event_rule": lookup(self.r_event, self.r_event0, ev), "p_PW": p_w2}
        p_w2x = e_w2x = None
        if self.xd:
            p_w2x = self.w2x_iso.predict(self.w2x_entry.predict(d[ALL + XD]))
            e_w2x = self.w2x_size.predict(d[ALL + XD])
            mk.update({"pred_W2X": p_w2x * e_w2x, "exp_active_W2X": p_w2x})
            pp.update({"p_W2X": p_w2x, "p_PWX": p_w2x})
        if self.pw is not None:
            pw_mk, pw_pp = self.pw.predict(d, p_w2, e_w2, p_w2x, e_w2x)
            mk.update(pw_mk)
            pp.update(pw_pp)
        return mk, pp

    def predict_direction(self, d):
        return {"W2dir": self.dir_lgb.predict(d[ALL]),
                "rule_prior": lookup(self.dir_prior, self.dir_prior0, rule_dir(d)),
                "rule_habit": lookup(self.dir_habit, self.dir_habit0, np.floor(d.yes_share.fillna(0.5).values * 10).clip(0, 9)),
                "rule_favourite": lookup(self.dir_fav, self.dir_fav0, (d.mkt_last_price.fillna(0.5).values > 0.5).astype(int))}

    def importance(self):
        out = {}
        named = [("w2_entry", self.w2_entry), ("w2_size", self.w2_size), ("m", self.m)]
        if self.xd:
            named += [("w2x_entry", self.w2x_entry), ("w2x_size", self.w2x_size)]
        for name, m in named:
            gain = m.feature_importance("gain")
            order = np.argsort(gain)[::-1][:15]
            out[name] = [[m.feature_name()[i], round(float(gain[i] / gain.sum()), 4)] for i in order]
        return out


# ---------------------------------------------------------------------------------------------
def pw_entry_X(d):
    return np.column_stack([
        d.c_market.fillna(0), d.c_event.fillna(0), d.c_series.fillna(0), d.c_topic.fillna(0),
        np.log1p(d.pair_fills_in_market.fillna(0)), np.log1p(d.pair_days_since_last_fill.fillna(365).clip(lower=0)),
        np.log1p(d.mkt_taker_usd_7d.fillna(0).clip(lower=0)), np.log1p(d.mkt_traders_7d.fillna(0).clip(lower=0)),
        np.log1p(d.mkt_days_to_end.clip(lower=0).fillna(365)), (d.mkt_last_price.fillna(0.5) - 0.5).abs(),
        np.log1p(d.fills_7d.fillna(0).clip(lower=0)), np.log1p(d.usd_7d.fillna(0).clip(lower=0)),
    ]).astype(np.float64)


def pw_size_X(d):
    return np.column_stack([
        signed_log(d.pair_cum_taker_flow_yes_usd.fillna(0)), signed_log(d.pair_series_sibling_net_yes_usd.fillna(0)),
        signed_log(d.pair_event_sibling_net_yes_usd.fillna(0)), d.mkt_last_price.fillna(0.5) - 0.5,
        d.mkt_price_chg_7d.fillna(0), d.wallet_fed_lean.fillna(0) * d.mkt_fed_dir.fillna(0),
    ]).astype(np.float64)


def pwx_entry_X(d):
    """PWX's personal entry features: PW's 12 plus the wallet's 7/30-day activity in every category."""
    act = [d[f].fillna(0).clip(lower=0) for f in PWX_ACT]
    return np.column_stack([pw_entry_X(d)] + [a if f == "xd_days_active_30d" else np.log1p(a)
                                              for f, a in zip(PWX_ACT, act)]).astype(np.float64)


class PersonalModels:
    """PW: one small entry model (L2 logistic) and one size model (ridge) per heavy wallet, fitted on
    that wallet's own candidate rows from the history weeks plus the fold's training weeks, then
    blended with W2 by lambda = n / (n + k). Stored as coefficient arrays so scoring is vectorised.
    With xd, PWX is fitted on the same rows: a second personal entry model (pwx_entry_X), the same
    personal size model, blended with W2X instead of W2."""

    def __init__(self, xd=False):
        self.xd = xd

    def fit(self, con, cutoffs, lo, hi):
        t0 = time.time()
        self.lo, self.hi = lo, hi
        files = [(corpus.HISTORY_DIR if c < corpus.FIRST_CUTOFF else CORPUS_DIR) / f"T={c.isoformat()}.parquet" for c in cutoffs]
        files = "[" + ", ".join(f"'{p.as_posix()}'" for p in files if p.exists()) + "]"
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE pw_w AS
            SELECT wallet_id, count(*) FILTER (WHERE active_taker_7d) AS act, count(*) FILTER (WHERE NOT active_taker_7d) AS inact
            FROM read_parquet({files}) WHERE NOT c_random GROUP BY wallet_id HAVING act >= {min(PW_NMIN)}""")
        con.execute(f"""CREATE OR REPLACE TEMP TABLE pw_rate AS
            SELECT wallet_id, act, least(1.0, greatest({PW_NEG_RATIO} * act, {PW_NEG_MIN}) / greatest(inact, 1)) AS rate
            FROM pw_w ORDER BY wallet_id""")
        ids = [r[0] for r in con.execute("SELECT wallet_id FROM pw_rate ORDER BY wallet_id").fetchall()]
        E, S, X = 12, 6, 12 + len(PWX_ACT)
        self.ids = np.array(ids, dtype=np.int64)
        self.n = np.zeros(len(ids))
        self.e_coef, self.e_mean, self.e_sd = np.zeros((len(ids), E)), np.zeros((len(ids), E)), np.ones((len(ids), E))
        self.e_icpt, self.e_ok = np.zeros(len(ids)), np.zeros(len(ids), bool)
        self.s_coef, self.s_mean, self.s_sd = np.zeros((len(ids), S)), np.zeros((len(ids), S)), np.ones((len(ids), S))
        self.s_icpt, self.s_ok = np.zeros(len(ids)), np.zeros(len(ids), bool)
        self.x_coef, self.x_mean, self.x_sd = np.zeros((len(ids), X)), np.zeros((len(ids), X)), np.ones((len(ids), X))
        self.x_icpt = np.zeros(len(ids))
        cols = ", ".join(f"CAST(c.{f} AS FLOAT) AS {f}" for f in PW_RAW)
        xd_join = ""
        if self.xd:
            cols += ", " + ", ".join(f"CAST(x.{f} AS FLOAT) AS {f}" for f in PWX_ACT)
            xd_join = "LEFT JOIN xd x ON x.T = c.T AND x.wallet_id = c.wallet_id"
        # One scan of the weekly files into a temp parquet sorted by wallet; chunks then read slices of it.
        rows_path = TMP_DIR / f"pw_rows_{cutoffs[-1].isoformat()}.parquet"
        con.execute(f"""
            COPY (SELECT c.wallet_id, c.T, c.market_id, {cols}, CAST(c.active_taker_7d AS TINYINT) AS y, c.taker_net_yes_usd_7d AS net,
                         CASE WHEN c.active_taker_7d THEN 1.0 ELSE 1.0 / r.rate END AS w
                  FROM read_parquet({files}) c JOIN pw_rate r USING (wallet_id) {xd_join}
                  WHERE NOT c.c_random
                    AND (c.active_taker_7d OR (hash(c.wallet_id, c.market_id, c.T) % 1000000) < r.rate * 1000000)
                  ORDER BY c.wallet_id, c.T, c.market_id)
            TO '{rows_path.as_posix()}' (FORMAT PARQUET, ROW_GROUP_SIZE 100000)""")
        rows_used = 0
        for a in range(0, len(ids), PW_CHUNK):
            chunk = ids[a:a + PW_CHUNK]
            d = con.execute(f"""SELECT * FROM read_parquet('{rows_path.as_posix()}')
                                WHERE wallet_id BETWEEN {chunk[0]} AND {chunk[-1]}
                                ORDER BY wallet_id, T, market_id""").fetch_df()
            rows_used += len(d)
            start = np.searchsorted(d.wallet_id.values, chunk, side="left")
            end = np.searchsorted(d.wallet_id.values, chunk, side="right")
            for j, (s, e) in enumerate(zip(start, end)):
                i = a + j
                g = d.iloc[s:e]
                y = g.y.values.astype(int)
                self.n[i] = y.sum()
                if 0 < y.sum() < len(y):
                    X = pw_entry_X(g)
                    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-3)
                    lr = LogisticRegression(C=1.0, max_iter=300).fit(np.clip((X - mu) / sd, -PW_Z, PW_Z), y,
                                                                     sample_weight=g.w.values)
                    self.e_coef[i], self.e_icpt[i], self.e_mean[i], self.e_sd[i], self.e_ok[i] = lr.coef_[0], lr.intercept_[0], mu, sd, True
                    if self.xd:
                        X = pwx_entry_X(g)
                        mu, sd = X.mean(0), np.maximum(X.std(0), 1e-3)
                        lr = LogisticRegression(C=1.0, max_iter=300).fit(np.clip((X - mu) / sd, -PW_Z, PW_Z), y,
                                                                         sample_weight=g.w.values)
                        self.x_coef[i], self.x_icpt[i], self.x_mean[i], self.x_sd[i] = lr.coef_[0], lr.intercept_[0], mu, sd
                act = g[g.y == 1]
                if len(act) >= PW_MIN_SIZE_ROWS:
                    X = pw_size_X(act)
                    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-3)
                    rg = Ridge(alpha=10.0).fit(np.clip((X - mu) / sd, -PW_Z, PW_Z), act.net.clip(lo, hi).values)
                    self.s_coef[i], self.s_icpt[i], self.s_mean[i], self.s_sd[i], self.s_ok[i] = rg.coef_, rg.intercept_, mu, sd, True
            del d
        rows_path.unlink(missing_ok=True)
        self.stats = {"wallets": len(ids), "entry_models": int(self.e_ok.sum()), "size_models": int(self.s_ok.sum()),
                      "rows": rows_used, "wallets_ge": {n: int((self.n >= n).sum()) for n in PW_NMIN},
                      "history_cutoffs": sum(c < corpus.FIRST_CUTOFF for c in cutoffs), "seconds": round(time.time() - t0, 1)}
        return self

    @staticmethod
    def _logit(Xp, mean, sd, coef, icpt):
        z = (np.clip((Xp - mean) / sd, -PW_Z, PW_Z) * coef).sum(1) + icpt
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def predict(self, d, p_w2, e_w2, p_w2x=None, e_w2x=None):
        """pred_PW_n{N}_k{k} per pair for the whole grid (and pred_PWX_n{N}_k{k} with xd), plus the
        personal probabilities for the entry diagnostics."""
        idx = np.searchsorted(self.ids, d.wallet_id.values)
        idx = np.clip(idx, 0, len(self.ids) - 1)
        mine = self.ids[idx] == d.wallet_id.values
        p_w, e_w, p_x = np.zeros(len(d)), np.zeros(len(d)), np.zeros(len(d))
        ok_e, ok_s = np.zeros(len(d), bool), np.zeros(len(d), bool)
        if mine.any():
            sub, ii = d[mine], idx[mine]
            p_w[mine] = self._logit(pw_entry_X(sub), self.e_mean[ii], self.e_sd[ii], self.e_coef[ii], self.e_icpt[ii])
            if self.xd:
                p_x[mine] = self._logit(pwx_entry_X(sub), self.x_mean[ii], self.x_sd[ii], self.x_coef[ii], self.x_icpt[ii])
            s = (np.clip((pw_size_X(sub) - self.s_mean[ii]) / self.s_sd[ii], -PW_Z, PW_Z) * self.s_coef[ii]).sum(1) + self.s_icpt[ii]
            e_w[mine] = np.clip(s, self.lo, self.hi)
            ok_e[mine], ok_s[mine] = self.e_ok[ii], self.s_ok[ii]
        n = np.where(mine, self.n[idx], 0.0)
        out = {}
        bases = [("PW", p_w, p_w2, e_w2)] + ([("PWX", p_x, p_w2x, e_w2x)] if self.xd else [])
        for name, p_own, p_base, e_base in bases:
            for nmin in PW_NMIN:
                for k in PW_K:
                    lam = np.where(mine & (n >= nmin), n / (n + k), 0.0)
                    P = np.where(ok_e, lam * p_own + (1 - lam) * p_base, p_base)
                    E = np.where(ok_s, lam * e_w + (1 - lam) * e_base, e_base)
                    out[f"pred_{name}_n{nmin}_k{k}"] = P * E
        pp = {"p_PW": np.where(ok_e, p_w, p_w2)}
        if self.xd:
            pp["p_PWX"] = np.where(ok_e, p_x, p_w2x)
        return out, pp


# ---------------------------------------------------------------------------------------------
ENTRY_SCORES = ("p_W2", "p_W1", "p_A", "p_R1", "p_event_rule", "p_PW")  # p_PW: personal model where one exists, else W2
XD_SCORES = ("p_W2X", "p_PWX")                                          # added with xd
NB = 200_000         # logit-grid bins for the streamed entry metrics (width 3e-4 in logit)
LOGIT_LIM = 30.0


def logit_bin(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-13, 1 - 1e-13)
    z = np.log(p) - np.log1p(-p)
    return np.clip(((z + LOGIT_LIM) * (NB / (2 * LOGIT_LIM))).astype(np.int64), 0, NB - 1)


class StreamMetrics:
    """Entry metrics for one cutoff in bounded memory; nothing kept grows with the pair count.
    PR-AUC comes from per-bin positive/total counts on a fine logit grid: it equals sklearn's
    average_precision_score on scores rounded to that grid. recall@k keeps a running top k per
    market: the top k of a union is the top k of (the running top k + the new batch), so it is
    exact. ECE uses 10 equal-count bins built from the same grid (bin edges fall on grid points)."""

    def __init__(self, scores=ENTRY_SCORES, k=100, ece_score="p_W2"):
        self.scores, self.k, self.ece_score = scores, k, ece_score
        self.n = {s: np.zeros(NB) for s in scores}
        self.pos = {s: np.zeros(NB) for s in scores}
        self.top = dict.fromkeys(scores)
        self.sum_p = np.zeros(NB)
        self.act = None
        self.pairs = self.actives = 0

    def add(self, market_ids, y, tiebreak, preds):
        yf = y.astype(np.float64)
        self.pairs += len(y)
        self.actives += int(y.sum())
        a = pd.Series(yf).groupby(market_ids).sum()
        self.act = a if self.act is None else self.act.add(a, fill_value=0)
        for s in self.scores:
            p = np.asarray(preds[s], dtype=np.float64)
            b = logit_bin(p)
            self.n[s] += np.bincount(b, minlength=NB)
            self.pos[s] += np.bincount(b, weights=yf, minlength=NB)
            if s == self.ece_score:
                self.sum_p += np.bincount(b, weights=p, minlength=NB)
            df = pd.DataFrame({"m": market_ids, "y": y, "s": p, "t": tiebreak})
            if self.top[s] is not None:
                df = pd.concat([self.top[s], df], ignore_index=True)
            self.top[s] = df.sort_values(["m", "s", "t"], ascending=[True, False, True]).groupby("m").head(self.k)

    def prauc(self, s):
        n, pos = self.n[s][::-1], self.pos[s][::-1]
        keep = n > 0
        tp, fp = np.cumsum(pos[keep]), np.cumsum(n[keep] - pos[keep])
        if tp[-1] == 0:
            return None
        rec = tp / tp[-1]
        return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * tp / (tp + fp)))

    def recall(self, s):
        act = self.act[self.act > 0]
        hit = self.top[s].groupby("m").y.sum().reindex(act.index, fill_value=0)
        return float((hit / act).mean())

    def ece(self, bins=10):
        n, pos = self.n[self.ece_score], self.pos[self.ece_score]
        start = np.cumsum(n) - n  # pairs below each grid bin
        coarse = np.minimum((start * bins // max(self.pairs, 1)).astype(int), bins - 1)
        gap = np.bincount(coarse, weights=self.sum_p, minlength=bins) - np.bincount(coarse, weights=pos, minlength=bins)
        return float(np.abs(gap).sum() / max(self.pairs, 1))


def score_cutoff(con, models, c):
    t0, proc = time.time(), psutil.Process()
    agg, dirs, peak = [], [], 0
    sm = StreamMetrics(ENTRY_SCORES + (XD_SCORES if models.xd else ()))
    reader = con.execute(pair_sql([c], sample=False, xd=models.xd)).fetch_record_batch(BATCH)
    for batch in reader:
        d = batch.to_pandas()
        mk, pp = models.predict_pairs(d)
        agg.append(pd.DataFrame({"market_id": d.market_id.values, **mk}).groupby("market_id").sum())
        sm.add(d.market_id.values, d.y.values.astype(np.int64), d.tiebreak.values, pp)
        sel = (d.y.values == 1) & (np.abs(d.net.values) >= 10)
        if sel.any():
            ds = d[sel]
            dirs.append(pd.DataFrame({"yes": (ds.net.values > 0).astype(int), **models.predict_direction(ds)}))
        del d, mk, pp
        peak = max(peak, proc.memory_info().rss)
    mk = pd.concat(agg).groupby(level=0).sum()
    m = {"T": c.isoformat(), "pairs": sm.pairs, "actives": sm.actives, "base_rate": sm.actives / max(sm.pairs, 1)}
    for s in sm.scores:
        m[f"prauc_{s}"] = sm.prauc(s) if sm.actives else None
        m[f"recall100_{s}"] = sm.recall(s) if sm.actives else None
    m["ece_p_W2"] = sm.ece()
    m["expected_vs_actual_actives_W2"] = [float(sm.sum_p.sum()), sm.actives]
    m["peak_rss_mb"] = round(peak / 2**20)
    if dirs:
        dd = pd.concat(dirs, ignore_index=True)
        m["directional_actives"] = len(dd)
        for s in ("W2dir", "rule_prior", "rule_habit", "rule_favourite"):
            m[f"dir_logloss_{s}"] = float(log_loss(dd.yes.values, np.clip(dd[s].values, 1e-4, 1 - 1e-4), labels=[0, 1]))
    m["seconds"] = round(time.time() - t0, 1)
    return mk, m


def heavy_wallets(con, cutoffs, nmin=min(PW_NMIN)):
    """Wallets with >= nmin active candidate entries over `cutoffs` (history + the fold's training
    weeks, all before the fold): PersonalModels' heavy set, fixed from pre-fold data only."""
    files = [(corpus.HISTORY_DIR if c < corpus.FIRST_CUTOFF else CORPUS_DIR) / f"T={c.isoformat()}.parquet" for c in cutoffs]
    files = "[" + ", ".join(f"'{p.as_posix()}'" for p in files if p.exists()) + "]"
    return np.array([r[0] for r in con.execute(f"""
        SELECT wallet_id FROM read_parquet({files}) WHERE NOT c_random AND active_taker_7d
        GROUP BY wallet_id HAVING count(*) >= {nmin} ORDER BY wallet_id""").fetchall()], dtype=np.int64)


def restrict_xd(con, eligible):
    """Cross-market features only for `eligible` wallets; every other wallet gets missing values.

    Who was downloaded was decided with today's information (today's tracked wallets, today's
    lifetime fill counts for the bot skip), so "has XD features" would leak the future through
    missingness. Eligibility is instead the fold's heavy set, known before the fold starts
    (2026-09-27 review). All heavy sets are inside the downloaded 4,005."""
    con.register("xd_eligible_df", pd.DataFrame({"wallet_id": eligible}))
    con.execute("CREATE OR REPLACE TEMP TABLE xd_eligible AS SELECT CAST(wallet_id AS BIGINT) AS wallet_id FROM xd_eligible_df")
    con.execute(f"""CREATE OR REPLACE VIEW xd AS SELECT * FROM read_parquet('{XD_FEATS.as_posix()}')
                    WHERE wallet_id IN (SELECT wallet_id FROM xd_eligible)""")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def run_fold(fold, xd=False):
    t0 = time.time()
    fit_c, cal_c, test_c = fold_cutoffs(fold)
    print(f"[{fold}] fit {fit_c[0]}..{fit_c[-1]} ({len(fit_c)}), calib {cal_c[0]}..{cal_c[-1]}, "
          f"test {[c.isoformat() for c in test_c]}{', with XD' if xd else ''}", flush=True)
    if xd and not (RUN2_DIR / f"{fold}_markets.parquet").exists():
        raise SystemExit(f"run 3 would overwrite run 2's {fold} predictions: move data/preds/<fold>_* to {RUN2_DIR} first")
    con = connect(xd)
    # Rows load in a fixed order (T, market_id, wallet_id is unique per candidate pair): LightGBM's
    # bagging depends on row order, and an unordered parallel scan made W2 differ between runs.
    sample = SAMPLE_XD if xd else SAMPLE
    row_order = "T, market_id, wallet_id"
    if sample.exists():  # same rows as pair_sql(sample=True): the hash sample is deterministic
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{sample.as_posix()}')").fetchall()]
        row_order = row_order if "wallet_id" in cols else "ALL"  # the first sample has no wallet_id
        load = lambda cs: con.execute(  # noqa: E731
            f"SELECT * FROM read_parquet('{sample.as_posix()}') WHERE T IN ({', '.join(repr(c.isoformat()) for c in cs)})"
            f" ORDER BY {row_order}").fetch_df()
    else:
        load = lambda cs: con.execute(pair_sql(cs, sample=True, xd=xd) + " ORDER BY c.T, c.market_id, c.wallet_id").fetch_df()  # noqa: E731
    fit_df, cal_df = load(fit_c), load(cal_c)
    xd_info = None
    if xd:
        eligible = heavy_wallets(con, corpus.history_cutoffs() + fit_c + cal_c)
        restrict_xd(con, eligible)  # scoring and the per-wallet fit read XD through this view
        for d in (fit_df, cal_df):
            d.loc[~d.wallet_id.isin(eligible), XD] = np.nan
        xd_info = {"eligible_wallets": len(eligible),
                   "eligible_with_features": int(con.execute("SELECT count(DISTINCT wallet_id) FROM xd").fetchone()[0]),
                   "fit_rows_with_xd": float(fit_df.xd_fills_90d.notna().mean())}
        print(f"[{fold}] XD eligibility (heavy set before the fold): {xd_info}", flush=True)
    mkt_fit = con.execute(market_sql(fit_c)).fetch_df()
    mkt_cal = con.execute(market_sql(cal_c)).fetch_df()
    print(f"[{fold}] loaded {len(fit_df):,} fit / {len(cal_df):,} calib pair rows in {time.time() - t0:.0f}s", flush=True)
    models = Models(xd).fit(fit_df, cal_df, mkt_fit, mkt_cal)
    del fit_df, cal_df
    gc.collect()
    print(f"[{fold}] fitted in {models.stats['fit_seconds']}s, iters {models.stats['iters']}", flush=True)
    models.pw = PersonalModels(xd).fit(con, corpus.history_cutoffs() + fit_c + cal_c, models.lo, models.hi)
    con.execute("DROP TABLE IF EXISTS pw_w; DROP TABLE IF EXISTS pw_rate")
    gc.collect()  # memory only: the per-wallet training rows are gone before scoring starts
    print(f"[{fold}] per-wallet models: {models.pw.stats}", flush=True)

    mkt_test = con.execute(market_sql(test_c)).fetch_df()
    mkt_test["pred_R0"] = mkt_test.net_10_prev_7d.astype(float)
    mkt_test["pred_M"] = models.m.predict(mkt_test[MARKET])
    per_cutoff, parts = [], []
    for c in test_c:
        mk, m = score_cutoff(con, models, c)
        per_cutoff.append(m)
        mk = mk.reset_index().assign(T=pd.Timestamp(c))
        parts.append(mk)
        print(f"[{fold}] {c}: {m['pairs']:,} pairs, {m['actives']:,} active, PR-AUC W2 {m['prauc_p_W2']:.3f} "
              f"vs event-rule {m['prauc_p_event_rule']:.3f}, {m['seconds']}s, peak RSS {m['peak_rss_mb']} MB", flush=True)
    preds = pd.concat(parts, ignore_index=True)
    preds["T"] = pd.to_datetime(preds["T"]).astype("datetime64[ns]")
    mkt_test["T"] = pd.to_datetime(mkt_test["T"]).astype("datetime64[ns]")
    out = mkt_test.merge(preds, on=["T", "market_id"], how="left")
    for col in [c for c in preds.columns if c not in ("T", "market_id")]:
        out[col] = out[col].fillna(0.0)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["T", "market_id", "event_key", "net_10_7d", "gross_10_7d", "sub10_gross_7d", "net_10_24h", "net_cand_10_7d",
            "gross_cand_10_7d", "net_cand_10_24h", "n_cand_pairs", "has_corpus_rows", "net_10_prev_7d",
            "pred_R0", "pred_R1", "pred_M", "pred_A", "pred_W1", "pred_W2", "pred_W2d", "exp_active_W2", "exp_active_A"]
    keep += ["pred_W2X", "exp_active_W2X"] if xd else []
    keep += sorted(c for c in out.columns if c.startswith(("pred_PW_", "pred_PWX_")))
    out[keep].to_parquet(PRED_DIR / f"{fold}_markets.parquet", index=False)
    info = {"fold": fold, "xd": xd, "fit_cutoffs": [c.isoformat() for c in fit_c], "calib_cutoffs": [c.isoformat() for c in cal_c],
            "test_cutoffs": [c.isoformat() for c in test_c], "train_stats": models.stats, "pw_stats": models.pw.stats,
            "importance": models.importance(), "per_cutoff": per_cutoff, "seconds": round(time.time() - t0, 1),
            "settings": {"NEG_PCT": NEG_PCT, "WINSOR": WINSOR, "N_CALIB": N_CALIB, "SEED": SEED,
                         "PW": {"NMIN": PW_NMIN, "K": PW_K, "NEG_RATIO": PW_NEG_RATIO, "NEG_MIN": PW_NEG_MIN,
                                "MIN_SIZE_ROWS": PW_MIN_SIZE_ROWS},
                         "XD": XD if xd else None, "PWX_ACT": PWX_ACT if xd else None,
                         "row_order": row_order,  # runs 1-2 loaded training rows unordered
                         "LGB_BIN": LGB_BIN, "LGB_MKT": LGB_MKT, "duckdb_threads": corpus.DUCKDB_THREADS},
            "xd_eligibility": xd_info,
            # repeatability record (2026-09-27 review): package versions and the exact inputs
            "versions": {"python": sys.version.split()[0], "duckdb": duckdb.__version__, "lightgbm": lgb.__version__,
                         "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
            "inputs_sha256": {p.name: file_sha256(p) for p in ([sample] if sample.exists() else [])
                              + ([XD_FEATS] if xd else []) + [PANEL]}}
    (PRED_DIR / f"{fold}_pairs.json").write_text(json.dumps(info, indent=1, default=str))
    print(f"[{fold}] done in {time.time() - t0:.0f}s -> {PRED_DIR / (fold + '_markets.parquet')}", flush=True)
    con.close()


def build_sample(xd=False):
    t0 = time.time()
    have = [c for c in corpus.cutoffs() if (CORPUS_DIR / f"T={c.isoformat()}.parquet").exists()]
    con = connect(xd)
    out = SAMPLE_XD if xd else SAMPLE
    con.execute(f"COPY ({pair_sql(have, sample=True, xd=xd)}) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    n, a = con.execute(f"SELECT count(*), sum(y) FROM read_parquet('{out.as_posix()}')").fetchone()
    print(f"wrote {out}: {n:,} rows ({a:,} active) from {len(have)} cutoffs in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", help="comma list of: " + ",".join(FOLDS))
    ap.add_argument("--build-sample", action="store_true", help="extract the training rows of every cutoff once")
    ap.add_argument("--xd", action="store_true", help="run 3: add W2X and PWX (needs data/crossdomain/features.parquet)")
    args = ap.parse_args()
    if args.build_sample:
        build_sample(args.xd)
    for f in (args.fold.split(",") if args.fold else []):
        run_fold(f.strip(), args.xd)


if __name__ == "__main__":
    main()
