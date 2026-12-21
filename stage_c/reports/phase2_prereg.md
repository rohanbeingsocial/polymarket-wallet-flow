# Stage C, phase 2: evaluation plan, fixed before any model is fit

Written 2026-09-26 by CC1.1, before any model was trained or any test-fold number was seen. It
turns ML_PLAN.md SS6 (pre-registered 2026-09-25) into exact definitions, as ML_AGENT_INSTRUCTIONS.md
SS5/SS6 require. Where this file is more specific than ML_PLAN.md it does not change ML_PLAN.md's
bars; it only pins down what they meant. Any later change to this file is logged at the bottom
with its date and reason, and results from before the change are kept.

## 1. Folds (weekly cutoffs, Mondays 00:00 UTC, 2025-10-06 .. 2026-09-14)

A cutoff's labels cover (T, T+7d] and are available at T+7d. A fold's training set is every cutoff
with T+7d <= the first day of the test month. Weekly 7-day windows are adjacent, not overlapping,
so this rule is the only purge needed; no extra embargo.

| fold | role | test cutoffs | training cutoffs |
|---|---|---|---|
| May 2026 | **design only** (choose settings; never reported as a test) | 05-04 .. 05-25 | 2025-10-06 .. 2026-04-20 |
| Jun 2026 | test | 06-01 .. 06-29 | .. 2026-05-25 |
| Jul 2026 | test | 07-06 .. 07-27 | .. 2026-06-22 |
| Aug 2026 | test | 08-03 .. 08-31 | .. 2026-07-20 |
| Sep 2026 | test, **partial month** (2 cutoffs) | 09-07, 09-14 | .. 2026-08-24 |

Inside each fold, the last 4 training cutoffs are held out for early stopping and probability
calibration (isotonic), so calibration labels are also available before the test month. Models are
not refit on the held-out weeks.

Not untouched: T=2026-08-03 (Aug fold) and T=2026-01-05 were used in phase 1 to design candidate
generation (the topic floor, coverage). No model setting was chosen on them.

## 2. Targets

- **Primary: market-level, all-wallet, thresholded net taker flow over (T, T+7d]**,
  `net_10_7d(m, T)` = sum over wallets whose taker gross in m in the window is >= $10 of their
  signed YES taker $ (buy YES / sell NO = +). The excluded sub-$10 taker $ is reported per cutoff
  (`sub10_gross_7d`). This is the realised consensus the board shows. Built by `market_panel.py`.
- Secondary: the same over the declared candidate population only (coherent in $ with the
  pair-level sums), and the 24h horizon.
- Population: markets open at T (corpus.create_open_markets). A market with no activity has
  target 0 and stays in; a market with no candidate pair gets wallet-model prediction 0.

## 3. Models compared

| id | kind | uses wallet/pair info |
|---|---|---|
| R0 | "last week's flow continues": prediction = net_10 over (T-7d, T] | no |
| R1 | pair rules: P(active) = training rate by prior-contact state (market / event / series / topic), direction = the pair's own prior taker direction, else series, else event sibling, else wallet YES habit; size = training mean \|net\| per state | yes |
| M | market-only LightGBM regression of net_10_7d on market features at T (price, price changes, recent taker $, traders, days to end, tag, fee, neg-risk, Fed direction, last week's and last day's net flow) | no |
| A | retrained ablation: the W2 pair pipeline refit with only those market features, scored on the same candidate pairs | no (but it inherits the candidate count per market, which is pair information; disclosed) |
| W1 | simple wallet-aware: logistic P(active) + linear E[net \| active] on a handful of log-scaled wallet, pair and market features | yes |
| W2 | LightGBM: P(active_taker_7d) (isotonic-calibrated) x E[net \| active] | yes |
| W2d | LightGBM direct signed-net regression over all candidate pairs (the SS4 comparison) | yes |

Pair-level aggregation for R1/W1/W2/A: `pred_net(m,T) = sum_w P(active|X) * E[net|active,X]`
over the candidate pairs of m. W2d sums its direct predictions. Training uses candidate pairs only
(all active pairs plus a deterministic 1% hash sample of inactive pairs, weight 100); the random
tail is not used for training, because inference never scores non-candidates and its HT weights
(~3,000 per row) would swamp the candidate loss. Size targets are winsorised at the training
0.5%/99.5% quantiles; the resulting bias is measured on the design fold (aggregate $ calibration).

## 4. Primary metric and the bar

**Primary flow metric:** for each test cutoff, Spearman rank correlation across open markets
between predicted and actual `net_10_7d`; averaged over test cutoffs with equal weight per cutoff.
Ties get average ranks; zero-activity markets are included.

**Wallet information is declared useful only if** the best wallet-aware model (W1/W2/W2d, chosen on
the May design fold, not on test) beats the best non-wallet model (max of R0, M, A per fold) by at
least **+0.05** in pooled mean Spearman over Jun-Sep, with the 95% CI of the paired difference
above 0 under **both** resamplings in SS6 (events over the whole test period, and blocks of
consecutive test weeks). ML_PLAN.md's "beats R0 in >= 3 of 4 folds" is reported as a secondary
diagnostic. `evaluate.py` enforces the separation: it never pools May with test folds, and it
refuses test folds unless `--wallet-model` equals the choice written to `data/preds/eval_may.json`.

## 5. Secondary metrics (reported, not bars)

- Event-level Spearman (net summed per event) -- removes within-event duplication.
- Dollar-weighted direction score: sum(sign(pred) * actual) / sum(|actual|), in [-1, 1].
- Aggregate $: MAE of pred vs actual net per market; predicted vs actual total gross.
- Entry: PR-AUC and recall@100 per market vs "traded this event before" (ML_PLAN.md bar);
  calibration (reliability table, expected calibration error).
- Candidate coverage per test cutoff (context for every number), three ways: share of taker-active
  $; share of the sum over (wallet, market) pairs of |that pair's net| -- NOT a share of signed
  market-wide net, since wallets offsetting each other in a market count in full; and
  `oracle_cand`, the Spearman across markets between the candidates' actual net and all-wallet net
  (a coverage diagnostic, not a mathematical ceiling: candidate information could also predict the
  flow of wallets outside the candidates).

## 6. Uncertainty

Two resamplings of the paired per-cutoff difference, 1,000 replicates each, percentile 95% CIs; the
bar needs both lower bounds above 0.

- **Events**: events are indexed over the whole test period and resampled with replacement once
  per replicate; an event keeps the same weight (all its markets) in every cutoff of every fold,
  so an event open across several months is one cluster. Each cutoff's Spearman is recomputed and
  averaged.
- **Time blocks**: circular moving-block bootstrap over test cutoffs in date order, blocks of 4
  consecutive weeks, on the per-cutoff differences. It resamples calendar shocks shared by every
  market in a week. With ~16 test weeks this CI is itself rough and is not a guaranteed bound on
  anything; that limitation is stated with every CI.

The two CIs are separate checks, not a joint treatment of every dependence (events and weeks at
once, markets within an event, wallets across markets).

The per-cutoff spread is also reported.

**Not untouched:** T=2026-08-03 is a test cutoff that phase 1 used for design (SS1). `evaluate.py`
prints this disclosure with every test result and reports the pooled difference without it.

## 7. Not in this phase

Price-move, outcome and execution tests (SS7/SS8) come only after the flow result, and only if a
forecast survives. Permutation placebos (SS7) are designed with them.

## 8. Added model PW: per-wallet hybrid (added 2026-09-26, before any test score was opened)

The user asked for per-wallet models: fit each wallet on its own history, predict its entry and side,
and sum wallets into a simulated market flow. At the time this section was written, W2 had been
frozen on May and the jun..sep W2 predictions existed on disk, but `evaluate.py` had not been run on
any test fold. No test number had been seen.

**Why a hybrid.** Over the 34 weeks before June, 149,461 wallets entered at least one candidate
market (an entry is a >= $10 taker trade in the next 7 days). The median wallet has 2 entries. Only
2,071 wallets have >= 30, and 430 have >= 100. Those 2,071 carry 58.8% of the summed |pair net|
and 51.7% of taker $. A model per wallet only makes sense for the heavy ones.

**Definition.** For fold F, every step uses only weeks with T + 7d <= F's first day:
1. **History weeks.** Weekly cutoffs 2024-07-01 .. 2025-09-29 are built with the same corpus.py
   code (`corpus.py --history`). They are used ONLY for per-wallet models. The shared models (R1,
   M, A, W1, W2, W2d) keep exactly their current training weeks.
2. **Heavy set H_F.** Wallets with >= N_min entries (active_taker_7d candidate rows) over the
   history weeks plus F's training weeks.
3. **Personal rows.** For each w in H_F: all its active candidate rows plus a deterministic 5% hash
   sample of its inactive ones (weight 20).
4. **Personal entry model.** Per wallet, an L2 logistic regression (C = 1, standardised features)
   on 12 features: c_market, c_event, c_series, c_topic, log pair fills, log days since pair fill,
   log market taker $ 7d, log market traders 7d, log days to end, |price - 0.5|, log wallet fills
   7d, log wallet $ 7d.
5. **Personal size model.** Per wallet, a ridge regression (alpha = 10) of the winsorised signed
   net on active rows: signed-log own-pair, series and event prior flow, price - 0.5, 7d price
   change, Fed alignment, plus an intercept (the wallet's own YES/NO lean). Same winsor bounds as
   the fold's W2.
6. **Blend with W2.** With n_w = the wallet's training entries and lambda = n_w / (n_w + k):
   P = lambda * P_w + (1 - lambda) * P_W2 and E = lambda * E_w + (1 - lambda) * E_W2. Wallets
   outside H_F use W2 unchanged. Market prediction: pred_PW(m) = sum over candidate pairs of P * E.
   Implementation details fixed before any PW result was seen: features standardised per wallet with the
   spread floored at 1e-3 and clipped to +-5, and personal size predictions clipped to the fold's winsor
   bounds. A 6-week smoke test showed unclipped ridge predictions exploding on nearly constant features.
   Inactive rows are sampled per wallet at up to 20 per active row (at least 200) and weighted back;
   a wallet needs >= 10 active rows for a personal size model.
7. **Settings chosen on May only.** Grid N_min in {30, 100}, k in {10, 30, 100}; the pair with the
   highest May pooled Spearman is frozen, logged below, and then run once on jun..sep.

**Test.** Same primary metric, bar and both CIs as SS4/SS6, reported for PW against the best
non-wallet model. Also reported: PW - W2, paired, with both CIs, which answers "does
per-wallet fitting add anything over one shared model". W2's own bar result stays the primary
pre-registered comparison. PW is a second, pre-registered comparison and is labelled as such.

**Not used: Jev persona labels.** `wallet_labels` were produced as of 2026-09-25 from stats that
include outcomes and trades after every test cutoff, so as features they would leak the future.
Point-in-time labels would need a Jev run per cutoff. The code stats Jev saw (maker share, win rate,
edge, YES habit) are already point-in-time features of W2 and PW.

**Cross-market wallet history (user decision 2026-09-26).** At the user's request, every tracked
wallet's trades in ALL Polymarket categories are downloaded (Colab, `validation/fetch_crossdomain.py`).
The user chose to keep every test score sealed until this data is in, so that all versions are tested
together, once. From trades strictly before each cutoff T, the planned per-wallet point-in-time
features are:
- all-category activity over 7/30/90 days (fills, $, active days);
- category mix of 90-day $ (sports / politics / crypto / finance / other);
- YES habit, longshot (buy price < 0.2) and favourite (> 0.8) shares;
- maker share;
- resolved-market count, win rate and edge per bet, counting only markets resolved before T.
Wallets not downloaded get missing values. Two more models use them:
- **W2X** = W2 plus these features, same settings.
- **PWX** = the PW recipe on top of W2X, with the 7/30-day activity features added to the personal
  entry model.
The exact feature code is fixed and May-tuned before any test score is opened, like PW's grid.
Four wallet-aware models (W2, PW, W2X, PWX) are then compared against the same bar. W2 remains the
first, primary pre-registered comparison. The others are labelled as additional comparisons, and
the count of comparisons is stated with the results.

**Determinism.** jun..sep are re-run so PW and W2 come from the same process. The new W2 market
predictions are compared with the sealed first run: they must match up to LightGBM
thread-order noise. Any difference is reported. The sealed first run is the one used for W2's bar.

## Change log

- **2026-09-26 (CC1.1), after an external review, before any model was fit on real data**
  (`data/preds/` did not exist; only the synthetic smoke test had run). Changes:
  1. SS4/SS6: the bar now needs the CI above 0 under two resamplings, not one. Events are indexed
     over the whole test period instead of per fold, because the per-fold version gave an event
     that spans months independent weights in each month. A 4-week circular block bootstrap over
     test cutoffs was added for calendar shocks. Both changes make the bar stricter or equal.
  2. SS4: the test-fold guard is enforced in code, not only by convention. Before this change,
     `evaluate.py` without `--wallet-model` picked the best wallet model on whatever folds it was
     given, including test folds.
  3. SS6: the T=2026-08-03 disclosure is printed with every test result, alongside a without-it
     sensitivity.
  4. SS5: entry metrics are streamed per batch (`models.StreamMetrics`) so scoring memory does not
     grow with the cutoff. recall@100 is exact. PR-AUC equals sklearn's on scores rounded to a
     2e5-bin logit grid, within 2e-5 on a 1.5M-row synthetic test. ECE uses 10 equal-count bins
     cut at grid points; on the same test it equalled the old quantile-bin ECE to 6 decimals.
     These are secondary metrics, not bars.
  5. SS5: coverage wording. "|net| coverage" is the share of the summed |net| over (wallet, market)
     pairs, not of signed market-wide net. It is reported alongside $ coverage and `oracle_cand`.
- **2026-09-26 (CC1.1): wallet model frozen on the May design fold, before any test fold was fit.**
  The rule in SS4 (highest pooled Spearman among W1/W2/W2d on May) picked **W2**: W1 0.255, W2 0.403,
  W2d 0.356. Source: `data/preds/eval_may.json`, log `data/tmp/eval_may.log`.
  - Non-wallet models on May, for the record: R0 0.280, M 0.441, A 0.316. M is ahead of W2 by 0.038.
  - On the candidate-only target, W2 leads M (0.341 vs 0.307).
  - Candidate ceiling on May (`oracle_cand`): 0.76-0.79.
  - Nothing was tuned after seeing these numbers. No setting, feature or model was changed, and the
    test folds run with the code as it stands.
  - Test folds each run in their own process (memory only; results are unaffected).
- **2026-09-26 (CC1.1): the first-run predictions (W2 frozen, jun..sep scored, never evaluated) were copied to
  `data/preds/run1_sealed/` before the PW re-run.** W2's primary bar uses those files.
- **2026-09-26 (CC1.1): PW setting frozen on May, before any test score was opened: `PW_n100_k100`**
  (log data/tmp/pw_eval_may.log).
  - May pooled Spearman across the grid: n100_k10 0.368, n100_k30 0.373, n100_k100 0.386,
    n30_k10 0.364, n30_k30 0.370, n30_k100 0.384.
  - Same run: W2 0.385, M 0.441.
  - Run-to-run noise: W2 re-run 0.385 vs sealed run 1 0.403. The cause is the training rows' load
    order: `SELECT ... WHERE T IN (...)` has no ORDER BY, and LightGBM bagging depends on row order.
    The W2 bar keeps using run 1 as registered. Same-run comparisons (PW vs W2) are unaffected. The
    load order will be pinned before the W2X/PWX run.
- **2026-09-26 (CC1.1), memory-only code change after jun and jul ran (run 1):** the aug fit was
  killed for system low memory. `Models.fit` now builds the R1 rule tables from only the 11 columns
  they read, instead of concatenating the whole fit and calibration frames. The values and their
  order are the same; the resulting tables were verified identical on a 3-week slice. No model,
  setting or feature changed.
- **2026-09-26 (CC1.1): the PW re-run of jun..sep was killed for system low memory during jun
  scoring.** Memory-only change before restarting: the per-wallet temp tables are dropped and gc
  runs after the PW fit. No setting or model changed; may (PW) and the frozen choices stand.
- **2026-09-27 (CC1.1): run 3 (W2X, PWX) data and code, fixed before any W2X/PWX result and before any
  test score was opened.**
  1. Cross-market download finished for all 24,991 listed wallets (run on this PC over WARP, not
     Colab; same `fetch_crossdomain.py`). 24,780 have full history (121,269,400 fills); 211 were
     skipped as > 200k lifetime fills (high-frequency bots / market makers) and get missing XD
     features, like wallets never downloaded.
  2. The fills touch 2,027,983 distinct markets. About 92k (4.5%) are unknown to Gamma, nearly all
     in the block of condition ids starting `0x03` (91,586 of its 99,133; elsewhere ~0.05%). Sampled
     ones are parlays / combos ("A AND B AND C", mostly sports and esports), which Gamma does not list. They
     keep the existing rule in `crossdomain_features.py`: category "other", no outcome labels, no
     payouts. So they count in activity and in `xd_share_other_90d` (which therefore includes
     parlays), and never in YES share, win rate or edge.
  3. Training-row load order pinned (`ORDER BY T, market_id, wallet_id`), as promised above; run 3's
     W2 therefore need not equal run 1's or run 2's. W2's bar still uses the sealed run 1, PW's uses
     run 2 (`data/preds/run2_pw/`), and W2X/PWX are compared with the same-run W2.
  4. Performance-only: the XD fills are read through a view instead of a materialised table, and the
     Gamma lookup writes resumable 20k-market parts. Same values; `test_crossdomain_features.py` and
     `test_models_xd.py` pass (the latter's synthetic rows were fixed to be non-negative where real
     counts are; the model code did not change).
  5. PWX uses PW's grid (N_min in {30, 100}, k in {10, 30, 100}); its setting is frozen on May by the
     same rule (highest May pooled Spearman) and logged here before jun..sep run. Comparisons when the
     scores open: W2 (primary, registered first), then PW, W2X, PWX as 3 additional comparisons, 4 in all.
- **2026-09-27 (CC1.1): external review (Astra) of this plan and the code, before any test score was
  opened. Changes adopted:**
  1. **W2 is the only confirmatory test.** PW, W2X and PWX are exploratory. An exploratory model that
     clears the bar becomes a candidate for a fresh forward test; it cannot turn a primary failure into
     a success, so no multiple-testing adjustment is needed for the success claim. `evaluate.py` labels
     them this way.
  2. **Verdicts keep "better but below the bar" apart from "no evidence":** PASS, POSITIVE BUT BELOW THE
     BAR (both CIs above 0, gain < +0.05), NO CLEAR DIFFERENCE (a CI includes 0), WORSE (both CIs below 0).
     The bar itself is unchanged.
  3. **Each comparison uses its own run's non-wallet models.** Found while acting on the review:
     `evaluate.py` compared the sealed run-1 W2 with the best of R0/M/A from the LATEST predictions, i.e.
     after run 3 with run 3's M and A, which are LightGBM fits that differ between runs. Now W2 (run 1)
     is compared with run 1's R0/M/A, PW (run 2) with run 2's, and W2X/PWX with run 3's. The run-1
     predictions were copied into `run1_sealed/` untouched, so this restores the registered comparison.
  4. **Cross-market results features removed.** `markets.market_entry` takes `resolved_at` from
     closedTime, falling back to endDate, and accepts a closed market's prices as payouts once one
     reaches 0.99. Neither is a verified settlement with a known availability time, so
     xd_resolved_markets, xd_win_rate and xd_edge_per_bet are dropped (not replaced) for run 3.
  5. **xd_yes_share counts only Yes / No markets** (by outcome label). It used the first listed
     outcome, which on "Team A vs Team B" markets is a team, not a YES.
  6. **Markets Gamma does not return get category "unknown"**, not "other", with their own share
     feature, xd_share_unknown_90d (~92k markets, nearly all in the `0x03` id block; the sampled ones
     are parlays, which does not prove all are). Unknown coverage is to be reported by traded $ and by
     wallet, not only by market count.
  7. **Cross-market eligibility fixed from pre-fold data.** The download set was chosen with today's
     information (today's tracked wallets), so "has XD features" leaked the future through missingness.
     XD features now exist only for the fold's heavy set (>= 30 active entries over history + the
     fold's training weeks, the same set PW uses: may 2,175, jun 2,761, jul 3,413, aug 3,716,
     sep 4,005, all inside the download); everyone else gets missing values. **Open:** 142 (may) to
     172 (sep) of those heavy wallets were skipped as > 200k lifetime fills counted TODAY, so their
     missing features still depend on the future. Either they are downloaded (~110M fills), or W2X/PWX
     carry that limitation explicitly.
  8. **Repeatability:** run 3 sets LightGBM `deterministic=True, force_col_wise=True` (same seed,
     same thread count), and every fold records package versions and SHA-256 of its input files.
     Before any W2X/PWX result is used, the May fold is run twice with identical inputs and the
     predictions compared. Runs 1 and 2 stay as registered.
  9. **Attribution of PW:** PW gets 66 history weeks that W2 does not, so a PW gain would show personal
     fitting plus extra history, not personal fitting alone. No equal-history W2 is added now; the
     claim is limited accordingly. Distinct training weeks and events per heavy wallet are reported.
  10. **Wording:** the block CI is not a "floor" on uncertainty, and the two CIs are separate checks,
      not a joint treatment (SS6); `oracle_cand` is a coverage diagnostic, not a ceiling (SS5). The
      earlier change-log line "Candidate ceiling on May (oracle_cand)" should be read the same way.
  11. **Also open, raised by item 4:** Stage A's finance markets (the source of W2's point-in-time
      skill features) use the same payout rule and take `resolved_at` from closedTime (no endDate
      fallback). Gamma's sample markets show closedTime == umaEndDate (the UMA finalisation time), but
      that is unverified for the finance set. To be measured on the finance markets: the share whose
      payout rests on the 0.99 price rule rather than `umaResolutionStatus = resolved`, and any
      closedTime earlier than umaEndDate. W2's registered features are not changed; the measured
      exposure is reported with its result.
- **2026-09-27 (CC1.1): item 11 above measured, before any test score was opened** (`validation/settlement_check.py`,
  validation/data/settlement_check.json). Of the 52,290 finance markets whose results W2's skill features can
  count, Gamma reports 52,233 as `umaResolutionStatus = resolved` and 57 as `proposed` (payout taken from the
  0.99 price rule). For every verified market with a UMA finalisation time (245 lack one), Stage A's
  `resolved_at` (closedTime) equals `umaEndDate` exactly (gap 0 h at the 1st, 50th, 99th percentile and max),
  so no market is counted as resolved before its settlement was final. 0 payouts disagree with Gamma's final
  prices. Exposure: 6,612 of 1,059,512 (market, weekly cutoff) pairs (0.62%) rest on a proposed-not-final
  payout, all agreeing with the final result. W2's registered features are unchanged; this is reported with
  W2's result. The cross-market results features stay dropped for run 3: their lookup did not store UMA
  status, and their fallback to endDate is the larger risk.
- **2026-09-27 (CC1.1): cross-market market lookup complete:** 2,027,983 markets, 1,935,509 known to Gamma,
  92,474 unknown (4.6%). The user chose to download the 172 skipped heavy wallets in full (item 7), so
  their missing features no longer depend on today's fill counts.
- **2026-09-27 (CC1.1): item 9's evidence report** (`pw_diagnostics.py`, reports/pw_diagnostics.json;
  descriptive, nothing tuned). Heavy wallets for the frozen PW setting (N_min 100; 514 may .. 892 sep):
  median ~180 active entries from a median ~27 distinct weeks and ~53 distinct events (~3.8 entries per
  event); 10-13% have fewer than 10 distinct weeks, ~2% fewer than 10 events. At N_min 30 (2,175 ..
  4,005 wallets, the XD eligibility set): median ~47 entries, ~17 weeks, ~18 events; 15-22% under 10
  weeks and 13-27% under 10 events, so many of those wallets' entries are clustered in few events.
- **2026-09-27 (CC1.1): item 8's repeatability check, on a dry run** (cross-market data without the 172 bots,
  which were still downloading; logs data/tmp/dry_*.log). May fold run twice from a frozen copy of
  models.py with identical inputs (same SHA-256 for train_sample_xd, features, market_panel) and versions
  (python 3.10.4, duckdb 1.5.0, lightgbm 4.6.0, sklearn 1.6.1, numpy 2.2.6, pandas 2.2.3): every LightGBM
  model stopped at the same iteration; 2 of 23 prediction columns bit-identical, the rest within 3e-11 in
  $ (W1's logistic within 6e-5); largest per-cutoff Spearman difference across all models 3.6e-5, against
  0.018 for W2 between runs 1 and 2. The dry run is not evaluated and sets no choice; features, sample and
  May are rebuilt with the bots, and PWX is frozen on that run.
- **2026-09-27 (CC2.2, chain prepared by CC1.1): PWX setting frozen on May (run 3, with the bots), before any jun..sep run 3 fit: `PWX_n100_k10`** (log data/tmp/final_eval_may.log).
  - May pooled Spearman across the PWX grid: n100_k10 0.371, n100_k100 0.370, n100_k30 0.371, n30_k10 0.364, n30_k100 0.366, n30_k30 0.363.
  - Same run: W2 0.387, W2X 0.376, M 0.442, A 0.304, R0 0.280. W2 and PW choices unchanged (W2, PW_n100_k100).
- **2026-09-27 ~23:55 (CC2.2): test scores OPENED on the user's go**, after W2, PW, W2X and PWX were all frozen on May
  and run on jun..sep. One run of `python evaluate.py --folds jun,jul,aug,sep --wallet-model W2`
  (log data/tmp/eval_test_final.log, record data/preds/eval_jun_jul_aug_sep.json). Nothing was changed before or after.
  - **PRIMARY, confirmatory: W2 (run 1, sealed) vs the best non-wallet model of its own run (M jun/jul/aug, A sep):
    +0.0060 pooled Spearman (16 cutoffs); 95% CI events [-0.0054, +0.0184], time blocks [-0.0036, +0.0144].
    Bar +0.05 with both CIs > 0 -> NO CLEAR DIFFERENCE. The primary test FAILS.** Without the design-touched
    2026-08-03: +0.0057 (15 cutoffs).
  - Exploratory (cannot rescue the primary): PW_n100_k100 (run 2) -0.0242 vs best non-wallet -> WORSE, -0.0335 vs its
    own W2 -> WORSE. W2X +0.0010 -> NO CLEAR DIFFERENCE, -0.0065 vs same-run W2 -> WORSE. PWX_n100_k10 -0.0398 -> WORSE,
    -0.0409 vs W2X -> WORSE.
  - Pooled Spearman levels: W2 sealed 0.357, M 0.348, A 0.305, R0 0.227, W2X 0.350, PW 0.326, PWX 0.309; oracle_cand
    (candidates' actual net vs all-wallet net) ~0.79.
  - ML_PLAN SS6 pair-level bars, sealed W2, every test cutoff: Entry PASS (PR-AUC 0.217-0.239 vs event rule
    0.007-0.011; recall@100 0.89-0.93 vs 0.44-0.56), Direction PASS (log-loss 0.43-0.47 vs best rule 0.64-0.67),
    Flow vs persistence (R0) PASS 4/4 folds. Price and Outcome bars not run.
  - Secondary metric note: dollar-weighted direction (dwd) in sep is ~0.02-0.04 for every wallet model vs 0.36 for M
    and R0 (not a bar; unexplained).
  - Determinism: W2 re-run vs sealed run 1, per-cutoff |Spearman gap| mean 0.0055, max 0.0195.
