# Phase 2 diagnostic: plain-English summary

*2026-09-28, CC2.2; revised the same day by CC2.1 after an external review (see "What changed" at the end). This is the short version. Every number and method is in [`phase2_diagnostic_review.md`](phase2_diagnostic_review.md). The failed test result is unchanged; nothing here revises it.*

## What was tested

- Each week (16 weeks, Jun–Sep 2026), the model predicted which wallets would trade each open finance market in the next 7 days, on which side, and for how much. The wallet predictions were summed into one number per market (W2).
- The test: does W2 rank next week's real net flow across markets better than the non-wallet models? The opponent was the best of three each month: M (market features only), A, and R0 ("last week continues"). The pass bar was +0.05 Spearman, with both confidence intervals above 0.
- All models were frozen on May data before the Jun–Sep scores were opened, once.

## What happened

- **W2 beat the monthly-best opponent by only +0.006,** and both confidence intervals include 0. **Failed.**
- Against the fixed market-only model M, the lead is +0.009. That also fails.

## Is the result real?

- **Yes.** The diagnostic recomputed everything independently:
  - Scores matched the original record exactly.
  - The confidence intervals reproduced bit for bit.
  - Targets rebuilt from the 34.8M raw fills matched in all 16 weeks.
- Picking the strongest opponent each month cost W2 only 0.003 (+0.009 → +0.006), so it does not explain the failure.

## Where the value is lost (what the evidence does and does not show)

- **"Who will trade" is well calibrated, but that does not prove it is solved.**
  - 284k active pairs were predicted and 279k were observed.
  - Wallets that later traded big had higher probabilities.
- **"How much, and which side" is the weakest measured part.**
  - The amount model gets the direction right only 67% of the time.
  - It cannot pick out in advance which active wallets will trade large.
- **Is the amount model's size wrong? Mostly not, once measured fairly.**
  - An earlier draft said the biggest trades were predicted "7× too small". That figure grouped trades by their *real* size. Grouping by an outcome makes even a correct forecaster look too small on the biggest outcomes, so it was not evidence of a bias.
  - Grouping by the *predicted* size instead, the model matches the clipped target it was trained on (slope 1.02).
  - In its top predicted-size tenth, it predicts $1,041 and the real clipped flow is $1,052.
  - Against the real, unclipped flow, the same tenth is about 2× too small ($2,202). That gap is what training on clipped targets produces.
- **How much ranking is at stake: headroom, not proof.**

  | What is summed | Ranking score |
  |---|---:|
  | W2 as fitted | 0.36 |
  | Market-only model M | 0.35 |
  | W2, only on wallets that really traded | 0.39 |
  | Model amounts, only on wallets that really traded (no entry weighting) | 0.43 |
  | Model entry probabilities × real amounts, on wallets that really traded | 0.67 |

  - **Rows 3–5 all know who actually traded,** because a wallet that did not trade has a real amount of zero. None of them is a forecast.
  - Rows 3 and 5 use the same wallets and the same weights; only the amounts differ. So, *given perfect knowledge of who trades*, real amounts lift the score from 0.39 to 0.67.
  - This shows where the headroom is. It does not show that the entry model is good enough, or that amounts are the only problem, because the two are entangled.
- **Clipping: its effect on learning is untested.**
  - Clipping the realised targets removes 26–58% of each week's pair dollars, yet it barely changes how markets rank (0.99). So clipping does not distort the *scoring*.
  - Training on clipped targets is a different question. It changes which errors drive the fit, and the 2× size gap above shows it does shape the model. Whether an unclipped model would rank markets better was not tested.
- **September's direction failure is one market.** The Fed September "hike 25 bps" market (+$3.1M of buying) explains all of it. The raw data is clean, with no duplicate fills. The model gave several of the largest YES buyers negative amounts.

## Feature problems found (none fixed)

- **"Markets in this event" is not point-in-time by definition.**
  - It counts every sibling in the table, with no cutoff. An invariance test proves this: adding a future sibling changes the value.
  - For 17–19% of open markets it counts siblings whose start date is after the cutoff.
  - That 17–19% is *potential* exposure, not a verified leakage rate. Some of those siblings may already have been listed before their start date, and no listing timestamps are stored to check.
  - It is used mainly by the opponent M.
- **"Price fit" mixes YES and NO prices.** It is wrong for the 65% of active wallets that mostly buy NO.
- **"Sibling net YES flow" is a sum that doesn't mean much.** It adds YES dollars across mutually exclusive outcomes.

## Decision

- **Do not deploy the current wallet-flow model (W2) as an improvement over M.** That is what the test shows.
- **Wallet-based forecasting is not shown to be futile.** This model version failed; the approach was not disproven.
- **Keep M as the comparison baseline, not as a validated model.** M has not been validated for deployment, and it relies on the event-count feature above, so its own historical features need fixing too.
- **If work continues: one controlled experiment that changes only the amount model** (unclipped, or split into positive and negative parts). It is specified in §6 of the full review and has not been run.
- **The failed registered result stays as it is.** Any improvement claim needs fresh prospective evidence: predictions frozen before October's outcomes, starting with the 2026-10-05 cutoff.
- **Jun–Sep can never again be an untouched confirmation set.**
  - The reviewer's view is that it may still be used for clearly labelled exploratory development.
  - The project rule (CLAUDE.md) currently says never re-tune on it.
  - Which rule applies is the project owner's decision.

## For a reviewer: how to check it

| What | Where |
|---|---|
| Pre-registered rules and change log | `stage_c/reports/phase2_prereg.md` |
| Full diagnostic review | `stage_c/reports/phase2_diagnostic_review.md` |
| Original test output | `stage_c/data/tmp/eval_test_final.log` |
| Sealed predictions (read only) | `stage_c/data/preds/run1_sealed/` |
| Diagnostic scripts | `stage_c/diagnostics/` |
| Diagnostic outputs (JSON) | `stage_c/data/diagnostics/phase2/` |

Run order, from `stage_c/`:

1. `python diagnostics/reproduce.py`: scores and confidence intervals.
2. `python diagnostics/target_check.py`: targets rebuilt from raw fills.
3. `python diagnostics/reconstruct_w2.py` (the heavy step):
   - It refits the shared W2 model once per month with run 3's settings, then saves its wallet-level predictions. It does not fit a separate model per wallet.
   - Run 1 saved no wallet-level predictions, so this re-creation stands in for them.
   - It matches run 3 exactly, and the sealed run at 0.94–0.97 rank correlation.
4. `python diagnostics/components.py` and `python diagnostics/clipping.py`: the amount-model and clipping analysis.
5. `python diagnostics/amount_calibration.py`: the amount model's calibration, grouped by predicted size.
6. `python diagnostics/dwd.py`, then `python diagnostics/case_4234.py`: the September direction failure. Both read the Postgres `pmwi` database, read-only.
7. `python diagnostics/feature_audit.py`: the feature timing and meaning checks.

## What changed after the external review (2026-09-28)

1. **The 0.67 score.**
   - Before: "proof" that amounts are the problem.
   - Now: headroom that assumes knowing who traded.
2. **Clipping.**
   - Before: "not the cause".
   - Now: small direct effect on rankings; effect on learning untested.
3. **The "7× too small" claim.**
   - Before: evidence of under-sizing.
   - Now: withdrawn as a bias claim, because it grouped trades by real size.
   - A new check groups by predicted size: calibrated against the clipped target, about 2× short against unclipped flow (`amount_calibration.py`).
4. **Leakage.** The 17–19% is now labelled potential exposure, not a verified leakage rate.
5. **Decision.**
   - Before: "stop this approach".
   - Now: "do not deploy this model over M". M is a comparison baseline, not a validated model.
6. **Two factual fixes.**
   - +0.006 is against the monthly-best opponent; against fixed M it is +0.009.
   - `reconstruct_w2.py` refits the shared model; it does not fit one model per wallet.
