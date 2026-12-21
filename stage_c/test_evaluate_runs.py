"""Checks for evaluate.py's same-run references and verdicts (2026-09-27 review). No sealed score is read.

Fake runs in a temp directory, built from the May DESIGN fold's run-2 predictions only (May is never
a test fold). The latest run's M is made useless (noise) and run 1's M is the truth itself, so:
1. the primary comparison (run-1 W2) must be referenced to run 1's best non-wallet model (M_sealed),
   never to the latest run's R0/M/A;
2. the PW comparison (run 2) must be referenced to run 2's non-wallet models;
3. verdicts use the four labels, and the exploratory comparisons are labelled exploratory.

    python test_evaluate_runs.py
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as ev

REAL = ev.PRED_DIR
rng = np.random.default_rng(3)


def main():
    may = pd.read_parquet(REAL / "run2_pw" / "may_markets.parquet")  # design fold, run 2
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "run1_sealed").mkdir()
        (tmp / "run2_pw").mkdir()
        truth = may.net_10_7d.astype(float).values
        for fold in ("may", "jun"):
            d = may.copy()
            latest = d.copy()
            latest["pred_M"] = rng.normal(size=len(d))  # the latest run's M: noise
            latest["pred_A"] = rng.normal(size=len(d))
            latest["pred_R0"] = rng.normal(size=len(d))
            for c in [c for c in d.columns if c.startswith("pred_PW_")]:
                latest[c] = d[c]
            latest["pred_W2X"] = truth + rng.normal(size=len(d)) * np.abs(truth).mean()
            latest["pred_PWX_n100_k100"] = latest["pred_W2X"]
            latest.to_parquet(tmp / f"{fold}_markets.parquet", index=False)
            run1 = d.copy()
            run1["pred_M"] = truth  # run 1's M is perfect, so its W2 cannot beat it
            run1.drop(columns=[c for c in d.columns if c.startswith("pred_PW_")]).to_parquet(
                tmp / "run1_sealed" / f"{fold}_markets.parquet", index=False)
            run2 = d.copy()
            run2["pred_A"] = truth  # run 2's A is perfect
            run2.to_parquet(tmp / "run2_pw" / f"{fold}_markets.parquet", index=False)
        rec = json.loads((REAL / "eval_may.json").read_text())
        rec["choice_PWX_"] = "PWX_n100_k100"
        (tmp / "eval_may.json").write_text(json.dumps(rec))

        ev.PRED_DIR, ev.SEALED_DIR, ev.RUN2_DIR = tmp, tmp / "run1_sealed", tmp / "run2_pw"
        sys.argv = ["evaluate.py", "--folds", "jun", "--wallet-model", rec["wallet_model_choice"]]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ev.main()
        text = out.getvalue()
        res = json.loads((tmp / "eval_jun.json").read_text())

        prim = res["primary"]
        assert prim["model"].endswith("_sealed"), prim["model"]
        assert set(prim["reference"].values()) == {"M_sealed"}, prim["reference"]
        pw = [c for c in res["comparisons"] if c["model"].startswith("PW_") and c["is_bar"]][0]
        assert set(pw["reference"].values()) == {"A_run2"}, pw["reference"]
        w2x = [c for c in res["comparisons"] if c["model"] == "W2X" and c["is_bar"]][0]
        assert not any(v.endswith(("_sealed", "_run2")) for v in w2x["reference"].values()), w2x["reference"]
        labels = {"PASS", "POSITIVE", "POSITIVE BUT BELOW THE BAR", "WORSE", "NO CLEAR DIFFERENCE (a CI includes 0)"}
        assert all(c["verdict"] in labels for c in res["comparisons"]), [c["verdict"] for c in res["comparisons"]]
        assert prim["verdict"] == "WORSE", prim  # nothing beats a perfect reference
        assert "PRIMARY, CONFIRMATORY" in text and "EXPLORATORY comparison 1" in text and "ADDITIONAL" not in text
        print("ok: primary vs run 1's own M (M_sealed), PW vs run 2's own A (A_run2), W2X vs the latest run; "
              f"verdicts {sorted({c['verdict'] for c in res['comparisons']})}")
    finally:
        ev.PRED_DIR, ev.SEALED_DIR, ev.RUN2_DIR = REAL, REAL / "run1_sealed", REAL / "run2_pw"
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
