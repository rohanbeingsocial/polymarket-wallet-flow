"""Shared helpers for the post-test Phase 2 diagnostics (PHASE2_DIAGNOSTIC_INSTRUCTIONS.md).

Everything here is READ-ONLY with respect to the registered experiment: original predictions,
evaluation records, corpus files and logs are only read. Outputs go to data/diagnostics/phase2/.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import psutil

STAGE_C = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_C))

DATA = STAGE_C / "data"
PRED = DATA / "preds"
RUN1 = PRED / "run1_sealed"   # registered W2 test (sealed run 1)
RUN2 = PRED / "run2_pw"       # registered PW test
RUN3 = PRED                   # latest run (W2X / PWX)
OUT = DATA / "diagnostics" / "phase2"
OUT.mkdir(parents=True, exist_ok=True)
TEST_FOLDS = ["jun", "jul", "aug", "sep"]
NON_WALLET = ["R0", "M", "A"]
DESIGN_TOUCHED = "2026-08-03"
DUCKDB_MEM = os.environ.get("DIAG_DUCKDB_MEM", "1GB")
DUCKDB_THREADS = int(os.environ.get("DIAG_DUCKDB_THREADS", "2"))


def connect():
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{DUCKDB_MEM}'")
    con.execute(f"PRAGMA threads={DUCKDB_THREADS}")
    tmp = DATA / "tmp" / "diag_duckdb"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"PRAGMA temp_directory='{tmp.as_posix()}'")
    return con


def sha256(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def avg_rank(x):
    """1-based average ranks (ties share the mean of their positions), written independently of
    scipy.stats.rankdata."""
    x = np.asarray(x, dtype=np.float64)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    return (upper - (cnt - 1) / 2.0)[inv]


def spearman(pred, act):
    """Average-rank Spearman; a constant vector ranks nothing -> 0.0 (evaluate.py's convention).
    Raises on NaN so a missing value can never be ranked silently."""
    pred, act = np.asarray(pred, dtype=np.float64), np.asarray(act, dtype=np.float64)
    if np.isnan(pred).any() or np.isnan(act).any():
        raise ValueError("NaN in Spearman input")
    rp, ra = avg_rank(pred), avg_rank(act)
    sp, sa = rp.std(), ra.std()
    if sp == 0 or sa == 0:
        return 0.0
    return float(((rp - rp.mean()) * (ra - ra.mean())).mean() / (sp * sa))


class Resources:
    """Wall time and peak RSS of this process (sampled whenever tick() is called)."""

    def __init__(self):
        self.t0, self.proc, self.peak = time.time(), psutil.Process(), 0

    def tick(self):
        self.peak = max(self.peak, self.proc.memory_info().rss)
        return self.peak

    def record(self):
        self.tick()
        return {"seconds": round(time.time() - self.t0, 1), "peak_rss_mb": round(self.peak / 2**20)}


def versions():
    import lightgbm
    import scipy
    import sklearn
    return {"python": sys.version.split()[0], "duckdb": duckdb.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "lightgbm": lightgbm.__version__,
            "sklearn": sklearn.__version__}


def write_json(name, obj):
    path = OUT / name
    path.write_text(json.dumps(obj, indent=1, default=str))
    return path


def load_markets(run_dir, folds=TEST_FOLDS, cols=None):
    """Concatenate a run's market-level prediction files in fold order (the order evaluate.py used)."""
    parts = []
    for f in folds:
        d = pd.read_parquet(run_dir / f"{f}_markets.parquet", columns=cols)
        d["fold"] = f
        parts.append(d)
    return pd.concat(parts, ignore_index=True)
