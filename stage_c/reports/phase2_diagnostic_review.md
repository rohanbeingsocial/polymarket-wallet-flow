# Phase 2 diagnostic review: why wallet predictions do not improve aggregate flow

*2026-09-28, CC2.2. Post-test, exploratory work under `PHASE2_DIAGNOSTIC_INSTRUCTIONS.md`. The registered primary result is unchanged: **sealed W2 fails** (+0.0060 mean Spearman over the registered opponent, bar +0.05, both confidence intervals include 0). Nothing below revises that verdict. Original predictions, evaluation records, corpus files and logs were only read.*

*Revised 2026-09-28 by CC2.1 after an external methodology review. Changes:*
- *Items 2, 3, 5 and 6 and §2, §3, §5 and §6 are reworded to what the evidence supports.*
- *The "7× too small" figure is withdrawn as a bias claim. A new calibration check, bucketed by the prediction, replaces it (§2, `diagnostics/amount_calibration.py`).*
- *Every number that was already in this report is unchanged.*

## Answer first

1. **The score is reproduced exactly, and scoring errors are ruled out.**
   - Independent Spearman matches the original evaluation record to 0.0 on all 64 (cutoff, model) values.
   - The original bootstrap intervals reproduce bit for bit.
   - Recomputing the targets from 34.8M raw fills matches the market panel and the corpus labels in all 16 test weeks.
2. **The signed-dollar amount model is the weakest measured component, and it is where the largest headroom sits.** That is not proof that entry is solved, or that amounts are the only problem.
   - Entry probabilities are well calibrated in aggregate, and the wallets that later traded big were given *higher* probabilities.
   - The amount regressor that W2 actually sums gets the sign right on only 67% of directional active pairs (65.7% balanced).
   - **Its scale is not badly biased when measured fairly.** Bucketed by the *prediction*:
     - Against the clipped target it was trained on, e is calibrated (slope 1.02; top predicted-size decile $1,041 predicted against $1,052 realised).
     - Against the raw net it is about 2× short in that decile (slope 3.1), which is what training on clipped targets implies.
     - The earlier "shrinks large trades about 7×" came from bucketing on the *realised* |net| (§2), which makes any expected-value predictor look too small on its largest outcomes.
   - Descriptive substitutions. Every row except the first *uses knowledge of which wallets actually traded*, because a wallet that did not trade has realised net 0:

     | Substitution | Pooled Spearman vs the all-wallet target |
     |---|---|
     | W2 as fitted | 0.356 |
     | W2's own terms (p × e), wallets that really traded only | 0.385 |
     | Model amounts on the wallets that really traded | 0.426 |
     | Model entry probabilities × realised amounts, wallets that really traded | 0.672 |

     The second and fourth rows differ only in the amounts. So, *given oracle activity*, realised amounts are worth 0.385 → 0.672. This is headroom under oracle knowledge of who trades, not a decomposition of W2's loss into entry and amount parts.
3. **Clipping's direct effect on realised market rankings is small. Its effect on learning is untested.**
   - Per-pair clipping removes 26–58% of each week's pair |net| mass, yet the clipped and raw candidate targets rank markets almost identically (Spearman 0.989–1.000).
   - W2 scores 0.316 against the clipped target and 0.313 against the raw one.
   - So clipping does not distort the *evaluation*.
   - Training on clipped targets is a separate question: it changes which errors drive the fit and which splits are learned, and the 2× tail shortfall above shows it does shape e. Whether an unclipped fit would rank markets differently was not tested (§6).
4. **The September DWD failure is one market.** On 2026-09-14, market 4234 (Fed September, "hike 25 bps"; +$3.09M all-wallet net) accounts for +0.633 of M's +0.633 advantage. The raw tape reconciles exactly and no taker fills are duplicated. W2's amount regressor gave several of the largest YES buyers negative amounts.
5. **One feature definition is proven not to be point-in-time, and two features are semantically wrong.**
   - `mkt_markets_in_event` counts siblings that start after T for 17–19% of open markets. The invariance test fails for the current definition and passes for an observed-by-T count.
   - The *definition* is proven wrong. The 17–19% is potential exposure, not a verified leakage rate, because a sibling that starts later may already have been listed at T, and no listing timestamps are stored.
   - It is used mostly by the *opponent* M, at 1.9–2.8% gain.
   - `pair_price_fit` compares a wallet's average price across YES and NO tokens with the YES price. That is wrong for the 65% of active pairs that mostly buy NO.
   - `pair_event_sibling_net_yes_usd` sums YES dollars across mutually exclusive outcomes.
6. **Decision: do not deploy the current wallet-flow model (W2) as an improvement over M.**
   - This does not show that wallet-based forecasting is futile.
   - M stays as the comparison baseline. It is not validated for deployment, and its own historical-feature limitations (item 5) need addressing.
   - If work continues, the evidence supports one controlled, amount-model-only experiment (§6). It is specified below but not fitted.
   - Any improvement claim needs fresh prospective evidence, starting with October predictions frozen in advance. The failed registered result stays as recorded.

---

## 1. Reproduction of the registered result

**Inputs.** `data/preds/run1_sealed/{jun,jul,aug,sep}_markets.parquet` (sealed W2 with its own R0/M/A), plus runs 2 and 3 for the integrity checks. Script: `diagnostics/reproduce.py`, output `data/diagnostics/phase2/reproduce.json`.

**Integrity checks, all passing:**
- **Keys:** 49,518 rows per run and no duplicate `(T, market_id)` keys in runs 1, 2 or 3. The key sets are identical across runs; any missing join raises an error.
- **Targets and event mapping:** `net_10_7d`, `net_cand_10_7d`, `gross_10_7d`, `n_cand_pairs` and `event_key` are identical across the three runs (max |difference| 0.0, 0 event mismatches).
- **NaNs:** none in any prediction or target column.
- **Constant predictions:** no model has a constant prediction in any test week.
- **Markets without candidate pairs:** 6–85 per week, and W2 is exactly 0 for all of them.
- **Ties and zero activity:** zero-activity markets are 663–1,041 per week and stay in the population. Tied target values make up 26–39% of each week, and ties get average ranks.
- **Time-block order:** chronological, confirmed.
- **Row order:** run 1's row order differs from run 3's. `evaluate.load()` builds its frame on the *latest* run and merges the sealed columns into it, so the original event bootstrap indexed events in run 3's order. With run 1's order, the event interval's lower end moves by 0.0005 (−0.0059 instead of −0.0054). This is resampling noise, not an error.
- **Targets recomputed from `fills.parquet`** (`diagnostics/target_check.py`):
  - In every test week, the ≥$10 taker net over (T, T+7d] equals `net_10_7d` (max |difference| 1.0e-8 $) and `net_cand_10_7d` (3.3e-9 $).
  - Pair level: 0 mismatches in net, gross and the active flag across 5.0–7.2M candidate pairs per week.
  - So the horizon and threshold are the same in the corpus labels and the panel.

**Scores.** The independent average-rank Spearman agrees with `scipy.stats.spearmanr` to 1.1e-16 and with the original record to 0.0.

| Comparison | Mean Spearman difference | Reference |
|---|---:|---:|
| Sealed W2 − monthly-best same-run opponent (M, M, M, A) | **+0.00604** | ≈ +0.0060 |
| Sealed W2 − fixed same-run M | +0.00919 | ≈ +0.0092 |
| Registered comparison without 2026-08-03 | +0.00566 | ≈ +0.0057 |
| Sealed W2 − fixed A / − fixed R0 | +0.0471 / +0.1305 | — |

Fold means are W2 / M / A: Jun 0.384 / 0.397 / 0.309, Jul 0.322 / 0.312 / 0.284, Aug 0.370 / 0.363 / 0.341, Sep 0.327 / 0.260 / 0.286. Pooled over the 16 weeks: W2 0.357, M 0.348, A 0.310, R0 0.227.

**Effect of choosing the opponent on test performance.** It lowers the difference by 0.0031 (from +0.0092 against fixed M to +0.0060). It makes the opponent stronger, as registered, and does not explain the failure: fixed M also fails the bar.

**Uncertainty.** The first row is the original, reproduced exactly. The other rows are sensitivities, not replacements for it.

| Procedure | 95% interval |
|---|---|
| Original event bootstrap, reproduced (seed 20260926, run-3 row order) | [−0.0054, +0.0184] |
| Original time-block bootstrap, reproduced | [−0.0036, +0.0144] |
| Event bootstrap, best opponent re-selected per fold in every replicate (seed 20260928) | [−0.0062, +0.0184] |
| Event bootstrap, fixed M | [−0.0032, +0.0234] |
| Time-block bootstrap, fixed M (seed 20260929) | [−0.0041, +0.0214] |

Every variant includes 0 and excludes +0.05. Neither bootstrap handles post-selection inference, or event and time dependence together; with 16 weeks both are rough. Dropping 2026-08-03 is only a sensitivity: it does not undo the candidate-design choices that week informed for the other weeks.

## 2. The prediction W2 actually uses

**How the market prediction is built** (`models.py`):

```text
p_wm = isotonic(W2 entry LightGBM(x_wm))        probability that wallet w takes >= $10 of taker flow in m
e_wm = W2 size LightGBM(x_wm)                   signed YES $ given activity, trained on clip(net, lo, hi)
pred_W2(m, T) = sum over candidate pairs of p_wm * e_wm          (predict_pairs, models.py:331-343)
```

**The separate YES/NO classifier is not part of W2's market prediction.** `dir_lgb` (models.py:310-312) is only called in `predict_direction` (358-362). That is invoked only in `score_cutoff` (604-607) to report `dir_logloss_*` (621-622). The passing Direction bar (log-loss 0.43–0.47 against 0.64–0.67) therefore says nothing about the component that is summed. It is also insufficient for a second reason: it scores a binary side with equal weight per trade, while the market sum is dominated by the dollar size of a few trades.

**Reconstruction, clearly labelled.** No run archived pair-level predictions or fitted models. Run 1 trained without a fixed row order or LightGBM's deterministic mode, so its pair predictions cannot be recovered. `diagnostics/reconstruct_w2.py` refits **only W2** per fold with run 3's code and settings: deterministic, col-wise, rows ordered (T, market_id, wallet_id), and LightGBM on 4 threads as in `run3_final.sh`.
- **Against run 3: exact.** Identical best iterations in all folds, and market sums within 3e-11 $ of run 3's archived `pred_W2`.
- **Against sealed run 1: close but not equal.** Per-week Spearman between the reconstructed and sealed market predictions is 0.940–0.975. Pooled score is 0.356 reconstructed vs 0.357 sealed.

**Everything below in this section is from the reconstruction, not exact run-1 results.** Output: `diagnostics/components.py` → `components.json`.

**Entry: good.** Calibration over all 90.2M candidate pairs of the 16 test weeks:

| p bin | pairs | mean p | observed | share of active pairs | share of active \|net\| $ |
|---|---:|---:|---:|---:|---:|
| < 1e-4 | 53.6M | 0.000025 | 0.000035 | 0.7% | 0.2% |
| 1e-4 – 1e-3 | 22.0M | 0.0002–0.0006 | 0.0003–0.0007 | 3.6% | 1.2% |
| 0.001 – 0.01 | 10.9M | 0.0018–0.0057 | 0.0018–0.0052 | 12.8% | 6.8% |
| 0.01 – 0.1 | 3.1M | 0.017–0.054 | 0.018–0.054 | 34.0% | 18.3% |
| 0.1 – 0.3 | 0.56M | 0.168 | 0.159 | 31.8% | 28.3% |
| ≥ 0.3 | 0.12M | 0.426 | 0.414 | 17.1% | 45.4% |

- **Totals:** 284,048 actives expected, 279,010 observed (+1.8%).
- **Large traders are not missed.** The top decile of realised |net| (≥ $653) had a median p of 0.226 against 0.097 for everyone else. The share with p < 0.01 was 10% against 15%.

**The signed-dollar regressor e: the weak part.** Measured on 239,514 directional active pairs, where |actual taker net| ≥ $10. The 39,496 active pairs below that are neutral and excluded, and 4,828 had |e| < $1.

- **Sign accuracy:** 67.4% overall and 65.7% balanced (YES recall 54.5%, NO recall 76.9%). The model predicts YES for 36% of pairs against 42% actual.
- **Dollar-weighted sign accuracy:** 73.2%.
- **Baselines on the same pairs** (added 2026-12-21, CC1.1, `diagnostics/sign_baselines.py`; past fills only): always-NO 57.8%; market's last-week flow 58.0%; wallet's own prior side in the same market 58.0% where available; wallet's overall YES/NO habit 64.1%. e beats the habit rule by +3.3 points (95% CI +2.1 to +4.5, bootstrap over markets) and in all 4 months (+6.6, +2.2, +1.7, +0.8). Dollar-weighted: 73.2% vs 64.7%.
- **Per fold:** accuracy 66.1–69.2%, balanced 64.0–66.6%.
- **Mean absolute error:**
  - $664 against the raw net.
  - $361 against the clipped target it was trained on.
  - The median error is only $66.
- **Aggregate bias:** mean e −$89 against mean net −$111 (−$99 once clipped). The sign of the aggregate bias is right; its size is too small.

**By actual |net| decile.** These are retrospective buckets for diagnosis only, never a live selection rule.

| decile | \|net\| range | share of \|net\| $ | mean \|net\| | mean \|e\| | sign accuracy | median p |
|---|---|---:|---:|---:|---:|---:|
| 1 | $10–14 | 0.2% | $12 | $44 | 57.6% | 0.049 |
| 5 | $40–57 | 0.7% | $48 | $78 | 65.2% | 0.096 |
| 9 | $253–653 | 6.0% | $407 | $255 | 72.5% | 0.172 |
| 10 | $653–$1.99M | **86.6%** | **$5,865** | **$793** | 73.8% | 0.226 |

**This table is not a calibration test** (corrected after external review). The buckets select on the realised outcome, so even a correctly calibrated expected-value predictor under-predicts the top bucket and over-predicts the bottom one. Also, |E[signed net]| is not E[|net|]: when the side is uncertain, the signed expectation shrinks toward 0. The ratio $5,865 / $793 is therefore *not* evidence that e under-sizes large trades by 7×.

**Calibration bucketed by the prediction** (`diagnostics/amount_calibration.py` → `amount_calibration.json`; all 279,010 active pairs, the population e is fitted for):

| predicted \|e\| decile | mean \|e\| | realised net in predicted direction | same, clipped | mean \|net\| | share of \|net\| $ | sign accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 1 | $2 | $1 | $1 | $68 | 1.2% | 51.2% |
| 5 | $28 | $31 | $25 | $117 | 2.0% | 64.9% |
| 9 | $217 | $220 | $221 | $607 | 10.4% | 79.5% |
| 10 | **$1,041** | **$2,202** | **$1,052** | $4,113 | 70.7% | 81.2% |

- **Against its own clipped training target, e is calibrated in scale.** OLS slope of clipped net on e is 1.02 (0.88–1.15 per fold). The top predicted decile is 1.01×.
- **Against the raw net, e is about 2× short in its top decile** (slope 3.1, 2.9–3.3 per fold). That is the expected consequence of fitting E[clip(net)], so it is a clipping effect on the model's dollar scale, not a separate miscalibration.
- **What e lacks is discrimination.**
  - In its top predicted decile, the net flow in the predicted direction ($2,202) is about half the gross |net| ($4,113), so roughly a quarter of those dollars go the other way.
  - 29% of the |net| dollars sit in deciles 1–9, where predicted sizes are small.
  - Sign accuracy rises with predicted size, from 51% to 81%.

Error is concentrated by event: the top 10 events carry 72% of pair-level absolute error, led by the Fed September, July and June decisions and the Strait of Hormuz markets.

**Descriptive substitutions** (market level; pooled Spearman over 16 weeks against the all-wallet / candidate target). These are *not* an additive or causal decomposition. S2 uses realised amounts, which are revealed only for pairs that actually traded. S3 is not a mathematical ceiling.

| Market prediction | vs all-wallet | vs candidate |
|---|---:|---:|
| Sealed W2 | 0.357 | 0.313 |
| Reconstructed W2 = Σ p·e | 0.356 | 0.312 |
| … its part from pairs that became active | 0.385 | 0.411 |
| … its part from pairs that stayed inactive | 0.337 | 0.287 |
| **S1** Σ over active pairs of e (perfect entry knowledge, model amounts) | **0.426** | 0.446 |
| **S2** Σ over active pairs of p × realised net (model entry, realised amounts) | **0.672** | 0.853 |
| **S3** realised candidate net (candidate population only) | 0.786 | 1.000 |
| M (market only) | 0.348 | 0.262 |

- **S1 and S2 both use oracle activity** (corrected after external review). A realised amount exists only for a pair that traded, so S2 = Σ p × realised net supplies future activity *and* future amounts, and inactive pairs contribute nothing.
  - The cleanest comparison holds the pairs and weights fixed: W2's active part, Σ over active pairs of p·e (0.385), against S2, Σ over active pairs of p·realised net (0.672).
  - Given oracle knowledge of who trades, realised amounts are worth +0.29 of pooled Spearman.
  - Restricting W2 to the pairs that became active, with its own amounts, moves only 0.356 → 0.385.
  - This locates headroom under oracle activity. It does not show that entry is solved, or that amounts are the sole problem, because activity and amount cannot be separated this way.
- **Most of W2's value comes from wallets that never traded.** 61–77% of W2's absolute market value comes from the millions of candidate pairs that stay inactive. That part alone ranks at 0.337, close to M's 0.348, which suggests much of W2's ranking power is market-activity information that M also has.
- **The candidate population is not the ceiling.** It already loses information (S3 0.786 against the all-wallet target), but it is well above what the model extracts.

## 3. Clipping the training target

Script: `diagnostics/clipping.py` → `clipping.json`. Bounds are each fold's own training bounds, identical in runs 1–3.

| fold | per-pair bounds used by W2/A/W1 | M's market-level bounds |
|---|---|---|
| Jun | [−13,285.07, +6,808.66] | [−142,318, +37,309] |
| Jul | [−12,643.23, +6,730.49] | [−130,694, +34,379] |
| Aug | [−11,989.23, +6,525.48] | [−118,219, +32,287] |
| Sep | [−11,872.51, +6,617.38] | [−100,457, +28,148] |

Across all 16 test weeks, on the declared candidate population:
- **Few pairs, most of the mass:** only 0.5–1.3% of active pairs lie outside the bounds, but they carry 40–70% (mean 55%) of pair |net| mass. Clipping removes 26–58% (mean 42%).
- **Signs rarely flip:** clipping reverses the sign of the market sum in 52 market-weeks in total (0–6 per week).
- **Rankings barely change:** Spearman between the raw and clipped candidate targets is 0.989–1.000 (mean 0.994).
- **Scoring against the clipped target** (a *different target*, diagnostic only): W2 0.316 against 0.313 raw, M 0.264 against 0.262, A 0.274 against 0.270, R0 0.202 against 0.202.
- **Dollar error:** scored against the clipped target instead of the raw one, W2's summed absolute error falls to 50% and its summed squared error to 3.4% of the raw-target values. For the Spearman metric the effect is nil.

**Reference case, reproduced** (T = 2026-09-14, market 4234, "Will the Fed increase interest rates by 25 bps after the September 2026 meeting?"):

| Quantity | Value |
|---|---:|
| September clip interval | [−11,872.51, +6,617.38] |
| Actual candidate net | +2,131,622 |
| Same realised pairs, each clipped | +80,288 (36 pairs above, 12 below, of 1,057 active) |
| Sealed W2 prediction | −38,861 |
| All-wallet actual net | +3,088,098 |

Even the *clipped* realised net is positive, while W2 predicted negative, so clipping the *target values* does not by itself explain this sign error. Section 4 shows the proximate cause.

Clipping is a modelling tradeoff that caps any single wallet's influence on the dollar sum. What §3 establishes is narrow: clipping realised targets barely changes market rankings, so it does not distort the evaluation. It does **not** establish that training on clipped targets leaves the learned model unchanged. Clipping changes which errors drive training and which splits are learned, and §2 shows the model's tail scale follows the clipped target. An unclipped fit could change the dollar sums, signs and possibly rankings. Nothing here shows whether it would, in either direction. That is the first variant of §6.

## 4. The September dollar-weighted direction failure

Script: `diagnostics/dwd.py` → `dwd.json`; `diagnostics/case_4234.py` → `case_4234.json`. DWD = Σ_m sign(pred_m) · actual_m / Σ_m |actual_m|. It is reproduced to 0.0 against the original record for W2 and M in every week.

**Pooled DWD:** W2 0.517, M 0.557, R0 0.550, A 0.399. Fold means for W2 / M: Jun 0.754 / 0.686, Jul 0.451 / 0.520, Aug 0.529 / 0.536, **Sep 0.022 / 0.361**.

**DWD is a few-market statistic.** The largest market holds 8–58% of a week's Σ|actual|. The biggest single-market contributions to M − W2:

| T | M − W2 | from the top market | top market |
|---|---:|---:|---|
| 2026-06-08 | −0.307 | −0.374 | 1759 Fed June "no change" (W2 right, M wrong) |
| 2026-07-06 | +0.251 | +0.253 | 3507 Fed July "no change" |
| 2026-09-14 | **+0.633** | **+0.633** | **4234 Fed September "hike 25 bps"** |
| other 13 weeks | −0.076 … +0.107 | — | Fed hike-in-2026, Fed cuts, gold, WTI, NVIDIA … |

`dwd.json` lists the top five contributors in every week, with all-wallet and candidate targets, predictions, candidate counts and signed coverage.

**Raw-tape check** of the top two contributors in every week plus market 4234 (32 market-weeks, Postgres read-only, session in UTC):
- **Totals:** the ≥$10 taker net recomputed from Postgres equals the panel target in all 32 (|difference| ≤ 1.5e-11 $).
- **Timing:** every timestamp falls inside (T, T+7d].
- **Maker/taker:** every taker fill has a maker fill in the same transaction.
- **Outcome labels:** always `["Yes", "No"]`, so the side mapping (buy Yes or sell No counts as +) is consistent.
- **Duplicates:** `fills.parquet` has no duplicate fill ids. Postgres has 0–132 fully identical rows per market-week, *all maker rows*: 0 identical taker rows, and a 0.0 effect on any taker target. Without an order id or log index they cannot be classified as duplicate ingestion or genuine identical partial fills, so no duplication is inferred.
- **Concentration:** in 4234 the largest wallet is 14% of |net| and the top five are 37%, spread over 1,983 wallets. This was broad buying, not one whale.

**Inside W2 for 4234** (reconstruction, which gives −44,944 against the sealed −38,861):
- **Entry was fine.** 1,177 actives were expected and 1,057 occurred, and the largest buyer (+$737k) had p = 0.76.
- **Amounts were the failure.** That buyer's e was +$1,424. Three of the ten largest YES buyers (+$109k to +$232k each) had negative e (−$579 to −$5,041).
- **The sums tell the same story:** Σ over active pairs of e = −$25k (S1, wrong sign), while Σ p × realised net = +$949k (S2, right sign).
- **By share of trades, the model looked YES-leaning:** it predicted YES for 72% of pairs against 46% actual. The sum was still set by a few large negative e values and missed the dollar size of the YES buyers.

**Influence, full population, nothing removed from the official score:**
- **Leave-one-event-out on DWD:** in the three weeks above, the top event *is* the whole advantage. In other weeks, removing the single most influential event changes the advantage by up to 0.27 (2026-08-10, Fed September), 0.17 (2026-08-17) and 0.16 (2026-06-22). The metric is unstable by construction.
- **Leave-one-event-out on the registered Spearman difference:** covering the 300 events with the most |actual| dollars (of 2,790), the pooled difference ranges from +0.0038 to +0.0079 against +0.0060 overall. No single event makes W2 pass or explains its failure.

## 5. Historical and semantic feature audit

Script: `diagnostics/feature_audit.py` → `feature_audit.json`.

**`mkt_markets_in_event`: definition confirmed not point-in-time.** `corpus.py:497` joins `SELECT event_key, count(*) FROM markets_x GROUP BY event_key` with no cutoff filter.
- **The stored value is the full-table count:** it equals the count over all listed markets for every open market in all 50 weeks (0 mismatches).
- **The reviewer's count reproduces:** 777 open markets with a non-null start date on 2026-09-14 whose event has a sibling starting after T.
- **How much it differs:**

  | Compared with | Share of open-market rows that differ | Excess siblings |
  |---|---|---|
  | Siblings started by T (corpus's own open rule) | 19.3% over all 50 weeks, 17.5% in test weeks | 1.8–11.9 on average in test weeks, up to 62 |
  | Siblings observed by T (any fill ≤ T) | 38.6% over all 50 weeks, 41.8% in test weeks | — |

- **Invariance test, run with the real corpus code:** `corpus.build_cutoff(write=False)` on 2025-10-06, then one synthetic sibling (starts 60 days after T, no fills) appended to the in-memory `markets_x`, then rebuilt.
  - The current definition changes 25 → 26 for all 24 open markets of "who-will-trump-nominate-as-fed-chair": **fails.**
  - The observed-by-T count stays at 23: **passes.**
  - Nothing else changed by more than 1e-9 relative. On the first of two runs, `mkt_taker_usd_7d` differed on 182 markets and did not recur, which is consistent with parallel float-summation order in DuckDB and worth knowing for exact rebuilds.
- **What is not known:** whether later-starting siblings were already *listed* at T. `start_at` is Gamma's startDate (createdAt only as a fallback). No creation or listing timestamp is stored locally, in Postgres or in any cache, so availability is not invented.
- **So the 17–19% is potential exposure, not a verified leakage rate.** The invariance test proves the *definition* can depend on records unavailable at T. It does not measure how often it did. Verifying the rate needs Gamma `createdAt` (or a listing time) for those siblings.
- **Who it affects:** mostly the opponent M, at 1.9–2.8% of M's gain. It is not in W2's top-15 importances. Its net effect on the W2 − M comparison is unknown without refits.
- **A corrected definition (observed-by-T count, clearly named) has not been built.** Fixing it cannot make the original corpus historically exact.

**`pair_event_sibling_net_yes_usd`: YES dollars summed across mutually exclusive outcomes.** It is event net YES minus this market's net YES (`corpus.py:578`), with no outcome alignment.
- **Where it is used:**
  - W2 entry, 2.1–2.2% of gain (in the top 15 in Jul and Aug only).
  - W2 size, 4.7–5.7% of gain, among the top features.
  - W2d and W2X.
  - The R1 direction rule, as a fallback after own-pair and same-series flow.
  - W1 `event_dir` and PW size.
- **Sign agreement with the realised direction** (directional active test pairs):

  | Events | Agreement | R1 rule's fallback cases |
  |---|---|---|
  | Mutually exclusive (neg-risk) | 74.4% | 67.6% of 14,559 |
  | Not neg-risk | 55.0% | 60.8% of 14,284 |

  Higher agreement where outcomes are *exclusive* is what a wallet-level "buys NO across the event" habit produces, not aligned directional conviction. The feature is correct per its definition. Treating it as directional evidence is not supported.
- **Also noted:** a pair's own cumulative taker flow agrees with next week's direction only 42.0% of the time in non-neg-risk markets and 67.2% in neg-risk ones. Positions are often reduced.

**`pair_price_fit`: confirmed semantic defect.** It is |avg_entry_price − YES last price|. `avg_entry_price` pools YES *and* NO token buys at each token's own price (`corpus.py:417-418`, `583`).
- **Who is affected:** 64.8% of active test pairs mostly buy NO (yes_share < 0.5), and for them the value compares a NO price with a YES price.
- **How much it moves:** using the NO-token price shifts their value by 0.42 on average, and by more than 0.3 for 54% of them.
- **Misclassification:** 18.5% look like a misfit while matching the NO token; 3.2% look like a fit on the wrong token.
- **Where it is used:** W2 size, 2.2–2.3% of gain.
- A cheap NO buy and a cheap YES buy are opposite directions, and the absolute difference erases that.

**Mutable metadata: remaining exposure, status only.**
- **Unchanged:** tags, fee rates and end dates are still today's values (phase 1 gate 7: documented, not verifiable).
- **Settled:** settlement times were verified as negligible exposure on 2026-09-27 (52,233 / 52,290 UMA-final; close time = finalisation time; 0.6% of market-weeks on proposed payouts).
- **Fixed on 2026-09-27:** cross-market features. Eligibility is now the pre-fold heavy set, and the results features were removed. That fix is not a current defect.

## 6. Decision and the one experiment the evidence supports

**Separating the findings:**

| Kind | Finding |
|---|---|
| Confirmed defects | `mkt_markets_in_event` is not point-in-time. `pair_price_fit` mixes token prices. Latent: `evaluate.load()` fills missing merged predictions with 0 (no effect here, since keys are identical). |
| Experimental limitations | No archived pair predictions, so a labelled reconstruction was used (0.94–0.97 agreement with run 1). No creation or listing timestamps, so the event-count exposure is potential, not verified. No order id or log index. 16 test weeks. The event interval depends on row order by ±0.0005. The oracle substitutions cannot separate entry from amount. |
| Modelling tradeoffs | Per-pair clipping with asymmetric bounds. A market sum over tens of millions of low-p pairs, where 61–77% of the value comes from wallets that never trade. Sibling YES flow summed across exclusive outcomes. |
| Hypotheses tested and not supported | Scoring error. Opponent selection causing the failure. Clipping of realised targets distorting the evaluation. Tape duplication or side mapping causing the September DWD. One event driving the result. |
| Not tested | Whether training on unclipped targets changes the learned model's ranking. Whether a better entry model would help without better amounts. |
| Best-supported reading | The signed-dollar amount model is the weakest measured component. Its sign accuracy is 67%, it cannot tell in advance which active pairs will be large, and its tail scale follows the clipped target (about 2× short against raw net). Under oracle activity, realised amounts show the most headroom. |

**Recommendation: do not deploy the current wallet-flow model (W2) as an improvement over M.**
- **The wallet layer is good at *who* shows up.** Entry is calibrated, and large traders are ranked up.
- **This version does not turn that into a better market ranking.** The amounts that dominate the sum are large trades the current amount model cannot discriminate.
- **Wallet-based forecasting is not shown to be futile.**
- **M stays as the comparison baseline, not as a validated model.** It relies on `mkt_markets_in_event` (§5), and its historical-feature limitations need fixing before it is treated as deployable.

**The one experiment that is justifiable, and not fitted.** If it is run at all, it is an amount-model-only exploratory check, with everything else fixed:
- **What stays fixed:** candidates, horizon, target, evaluation population, the entry model (p), clipping for the entry model, features, and the market-level opponents.
- **What changes, and nothing else:** e_wm, in two variants, reported separately:
  1. An unclipped signed-amount LightGBM with numerical safeguards (Huber or quantile-capped leaf values, and reported instability across seeds), as a tail-sensitivity comparison.
  2. A coherent two-part model: P(net > 0 | active) × E[net | net > 0, active] − P(net < 0 | active) × E[|net| | net < 0, active], with each expectation fitted on its own conditional subset.
- **Where it can be scored:** Jun–Sep 2026 only as *exploratory* (those outcomes are known). The external reviewer holds that Jun–Sep may be used for explicitly exploratory development. The project rule (CLAUDE.md) currently says never re-tune on it, and the project owner decides which applies. Either way, Jun–Sep can never again be an untouched confirmation set. A confirmation needs predictions frozen prospectively on untouched cutoffs, the first being 2026-10-05, with the model, feature availability, target, opponent (M, fixed, not selected on test), bar, and both bootstraps frozen in advance.
- **Expected value: low.** The headroom seen in S2 uses realised amounts, and nothing shows that pre-T features can size the top decile. Any data-bug fixes (the observed-by-T event count, token-consistent price fit) belong in a separate versioned corpus and a separate comparison, never mixed into this change.
- **Limits:** passing any flow diagnostic would not establish price predictability, profitability or permission to trade.

## 7. Reproduction, inputs, versions, resources

**Commands, run in order from `stage_c/`.** Each writes to `data/diagnostics/phase2/`, and none writes to `data/preds/`, the corpus or the logs.

```bash
python diagnostics/reproduce.py          # SS1 scores, integrity, original + sensitivity bootstraps   ~40 s, 0.3 GB
python diagnostics/target_check.py       # SS1.4 targets recomputed from fills.parquet              ~55 s, 0.2 GB
python diagnostics/reconstruct_w2.py     # SS2 labelled reconstruction (4 folds, one process)       ~21 min, peak 1.2 GB
python diagnostics/components.py         # SS2 entry / amount / substitutions                         ~2 s
python diagnostics/clipping.py           # SS3                                                         ~12 s
python diagnostics/amount_calibration.py # SS2 calibration of e bucketed by the prediction (review fix) ~3 s
python diagnostics/dwd.py                # SS4 incl. read-only Postgres tape checks                    ~2 min
python diagnostics/case_4234.py          # SS4 identical-row effect + inside market 4234              ~20 s
python diagnostics/feature_audit.py      # SS5 incl. two corpus.build_cutoff(write=False) runs         ~1 min, 0.8 GB
python diagnostics/feature_audit.py --invariance-only   # re-runs only the invariance check
```

**Settings.**
- **DuckDB:** 1 GB memory and 2 threads (`DIAG_DUCKDB_*`, or `STAGE_C_DUCKDB_*` for the corpus and models code).
- **LightGBM:** 4 threads, only in the reconstruction, to match run 3.
- **Seeds:** original bootstrap 20260926 (evaluate.SEED); sensitivity bootstraps 20260928 and 20260929; LightGBM 20260926.
- **Memory:** process RSS is sampled in every script and recorded as `resources` in each JSON. The largest was the reconstruction's September fold at 1,189 MB.

**Versions.** Python 3.10.4, DuckDB 1.5.0, NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.2, LightGBM 4.6.0, scikit-learn 1.6.1.

**Input hashes.** SHA-256 of every input (the 12 market-level prediction files of runs 1–3, `eval_jun_jul_aug_sep.json`, `market_panel.parquet`, `fills.parquet`, `train_sample_xd.parquet`, `markets.parquet`, and the reconstruction outputs) are recorded under `inputs_sha256` in each output JSON. For example, `reproduce.json` covers the prediction and evaluation files, and `recon/manifest.json` covers the training sample and panel.

**Checks that ran:**
- 64 Spearman values matched against the original record.
- 3-run key, target and event identity.
- Bit-exact bootstrap reproduction.
- 16-week target recomputation from raw fills, at market and pair level.
- Reconstruction equal to run 3 to 3e-11 $, with identical tree counts in all folds.
- The reconstruction's active-pair net equals the panel's `net_cand_10_7d` (script asserts).
- Clipping bounds identical across runs.
- DWD equal to the original record.
- 32 market-weeks reconciled against Postgres.
- The corpus-code invariance test, with the synthetic row removed afterwards (in-memory only; `markets.parquet` untouched).
