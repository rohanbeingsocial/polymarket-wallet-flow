# Stage C, phase 1: trade accounting, one trustworthy cutoff, and the implementation gates

**Scope of this report:** ML_AGENT_INSTRUCTIONS.md phase 1 only -- the trade-accounting audit
(SS1), one cutoff (T = 2026-08-03 00:00 UTC) built and reconciled against the original reference
numbers (SS2/SS3), the corrected target definitions verified on hand-worked examples (SS4/SS9),
and every SS9 gate run against that cutoff with numbers. No other cutoff was built, no model was
trained, and ML_PLAN.md was not edited (all per the coordinator's phase-1 instruction). Every
number below is reproducible by running the scripts named next to it.

**Code:** `stage_c/corpus.py` (builder), `stage_c/audit_trade_accounting.py` (SS1),
`stage_c/test_aggregation.py` (SS4/SS9 hand-worked examples), `stage_c/checks.py` (SS9 gates),
`stage_c/coverage_exact.py` (exact coverage buckets, 2.4).

```
python export.py                              # already done, not re-run (see HANDOFF.md)
python corpus.py --cutoff 2026-08-03 --force   # builds stage_c/data/corpus/T=2026-08-03.parquet
python audit_trade_accounting.py               # SS1
python test_aggregation.py                     # SS4/SS9 hand-worked examples
python checks.py                               # every SS9 gate
python coverage_exact.py --cutoff 2026-08-03   # where the missed taker flow goes
```

Low on RAM: prefix with `STAGE_C_DUCKDB_MEM=1GB STAGE_C_DUCKDB_THREADS=4` (same results, slower).

**Revised 2026-09-26 after review (CC1.1):** random-tail sampling bug fixed (2.5), leak test now
also requires identical pair sets (gate 1), exact coverage buckets added (2.4). Every number in
2.4, 2.5 and Section 5 is from the post-fix rebuild; all 7 gates pass.

---

## 1. Trade accounting audit (SS1)

### 1.1 How a fill represents makers, takers, and complementary-token matches

`fills` (Postgres `pmwi`, `stage_a/schema.sql`) has one row **per wallet per matched leg**, not
one row per on-chain trade. `tx_hash` (present in Postgres, **not exported to
`fills.parquet`** -- see 1.4) groups the rows that settled in the same transaction. Three real
examples, pulled straight from Postgres and reconciled by hand (`audit_trade_accounting.py`,
function `hand_reconcile_examples`):

**Ordinary match** (same outcome, opposite side, identical price & size) -- market 41409:
```
wallet 414625: BUY  outcome 0  7.27 @ 0.02  (taker)   net_yes leg = +0.1454
wallet 904253: SELL outcome 0  7.27 @ 0.02  (maker)   net_yes leg = -0.1454
sum(net_yes) = 0.000000
```
This is the general case: a taker leg `+p*size` and a maker leg `-p*size` at the *same* `p` and
`size` always cancel exactly, algebraically, regardless of which wallet is which. This is not a
property of this one trade -- it holds for every ordinary (same-outcome, opposite-side) match on
the tape, which is most of the volume.

**Complementary-token (mint) match** (different outcome, **same** side -- both wallets buying) --
market 40700:
```
wallet 690278: BUY outcome 0  5.0 @ 0.99  (taker)   net_yes leg = +4.9500
wallet 54:     BUY outcome 1  5.0 @ 0.01  (maker)   net_yes leg = -0.0500
sum(net_yes) = +4.900000        (2*p0 - 1)*size = +4.900000
```
and market 4819:
```
wallet 187:    BUY outcome 1 10.0 @ 0.938 (taker)   net_yes leg = -9.3800
wallet 397548: BUY outcome 0 10.0 @ 0.062 (maker)   net_yes leg = +0.6200
sum(net_yes) = -8.760000        (2*p0 - 1)*size = -8.760000
```
Here a taker buying YES is matched against a *resting buy-NO order*, via Polymarket's
complete-set mint: both wallets are buying, on opposite outcomes, and the trade does **not**
cancel -- it contributes `(2*p0 - 1) * size` to `net_yes_usd`, verified exactly against both
examples. Both wallets independently expressed a view; this is real signal, not duplication.

**Conclusion for accounting:** all-fill `net_yes_usd`, summed over the whole tape, is
algebraically **zero from every ordinary (same-outcome, opposite-side) match** and non-zero only
from the complementary-mint/merge subset plus whatever the maker population is doing net. That is
exactly why it is not a demand measure by itself (1.3).

### 1.2 Duplicate representations of the same fill

Checked two ways over the label window (T, T+7d] = 2026-08-03..2026-08-10 UTC
(`exact_duplicate_rows`):

| source | key | dup groups | excess rows | excess $ | % of window gross ($20,346,612) |
|---|---|---|---|---|---|
| Postgres (ground truth, has `tx_hash`) | tx_hash+market+wallet+outcome+side+price+size+ts | 933 | 1,448 | $132,834 | 0.65% |
| `fills.parquet` (no `tx_hash`) | market+wallet+outcome+side+price+size+ts | 4,162 | 6,221 | $225,142 | 1.11% |

The parquet-only proxy (no `tx_hash` available) over-flags by ~1.7x relative to the tx_hash
ground truth, because a handful of genuinely separate trades coincidentally share every other
column at one-second timestamp resolution (a busy maker posting several identical-size resting
orders is the common case, e.g. wallet 3 filling five separate 5.0-share orders at 0.65 within
one transaction -- confirmed distinct via `tx_hash` during manual inspection).

**Decision:** `corpus.py` does **not** deduplicate. Both floors are small (<=1.1% of window
gross), and the reference numbers this phase reproduces (100,361 pairs / $20,346,612, SS2 table
below) were themselves computed from the undeduplicated tape -- confirmed by exact match. This is
recorded as a follow-up, not fixed silently: `pull_fills.py` walks each market twice (a
taker-only feed, then the full feed, matched by a multiset key) and that matching logic is the
likely source; a proper fix needs `tx_hash` in the dedup key, which means adding it to
`export.py`'s column list (not done in phase 1, to avoid re-running a ~385MB, multi-minute
export for a <1.2%-of-gross issue that does not change any conclusion in this phase).

### 1.3 Maker vs taker cancellation -- the central question

`maker_taker_cancellation()` in `audit_trade_accounting.py`, both at the label window and the
whole tape, all naive-UTC (matching `corpus.py` exactly -- see 1.5 on why this needed a fix):

| | gross | net (signed) | \|net\|/gross |
|---|---|---|---|
| **Label window (7d), all fills** | $20,346,612 | -$3,272,734 | 16.08% |
| **Label window (7d), taker only** | $9,694,037 | -$1,289,835 | 13.31% |
| **Label window (7d), maker only** | $10,652,575 | -$1,982,899 | 18.61% |
| **Whole tape (3yr), all fills** | $4,395,260,832 | -$341,035,711 | 7.76% |
| **Whole tape (3yr), taker only** | $2,465,969,996 | -$326,393,231 | 13.24% |
| **Whole tape (3yr), maker only** | $1,929,290,837 | -$14,642,481 | 0.76% |

Two findings:

1. **At whole-tape scale, maker flow is close to neutral** (0.76% of maker gross), and almost
   all of the net signed $ is on the taker side (net_maker + net_taker = net_all, exactly, to the
   cent: -14,642,481 + -326,393,231 = -341,035,712 vs measured -341,035,711, rounding only).
   This matches the intuitive "liquidity providers net out over time" story and supports taker
   flow as the primary target.
2. **In a single week, maker flow is not neutral, and does not oppose taker flow** -- it
   *reinforces* it (net_maker and net_taker have the same sign in the label window, -$1.98M and
   -$1.29M). A model that assumed maker flow is a mechanical mirror of taker flow, or safe to
   ignore, would be wrong on a weekly horizon even though it is nearly right on a 3-year one.
   This is exactly why maker behaviour is kept as a **separate** feature/auxiliary target
   (`maker_net_yes_usd_7d`/`_24h` columns) rather than netted into the primary label.

**Concentration** (`maker_taker_cancellation`'s companion check): the top 10 wallets by
`|net_yes_usd|` in the window account for **$2,578,469 of the window's $3,272,734** all-fill
`|net_all|` (**78.8%**). A single week's all-fill net is a property of a handful of large
wallets, not a diffuse crowd signal -- another reason (on top of the cancellation issue) that it
should not be read as aggregate demand without clustering/winsorizing, which SS6 already
requires for the eventual evaluation.

### 1.4 What Postgres has that the parquet export dropped

`stage_a/schema.sql`'s `fills` table has `tx_hash bytea NOT NULL` (one column). `export.py`'s
column list is `id, market_id, outcome_idx, wallet_id, is_buy, price, size, ts, is_taker` --
**`tx_hash` is not exported.** Consequence, concretely: `corpus.py` cannot group fills by
settlement transaction, so it cannot exactly separate "the same trade reported twice" from "two
distinct trades that happen to match on every other column" (1.2), and cannot re-derive the
`is_taker` flag independently of what Stage A already computed. Everything else the corpus needs
(price, size, side, outcome, wallet, timestamp, maker/taker) is present and was cross-checked
row-count-identical against Postgres for the label window (337,151 = 337,151, SS9 gate 2).

### 1.5 A bug this audit found and fixed: Postgres session timezone

Postgres's session default timezone is IST (`Asia/Calcutta`), not UTC -- confirmed by
`encode(tx_hash,'hex')` timestamps carrying a `+05:30` offset. The first draft of both
`checks.py` and `audit_trade_accounting.py` compared a naive-UTC python `datetime` against
Postgres's `timestamptz` column with no explicit timezone, which Postgres silently interprets in
the *session* timezone -- shifting the query window by 5.5 hours relative to `corpus.py`'s
naive-UTC cutoff. This was caught by gate 2 initially failing with a fills-count mismatch
(338,616 vs 337,151) that had no other explanation, since `export.py` already converts to naive
UTC on the way out (`ts AT TIME ZONE 'UTC'`). Fix: `SET TIME ZONE 'UTC'` as the first statement
on every Postgres connection this phase opens (`pg_connect_utc()` in both files) -- a
session-local setting, not a change to `stage_a/db.py` or the schema. All numbers in this report
are post-fix and internally consistent (the whole-tape and window figures above, and every gate
in Section 5, use the corrected connection).

---

## 2. One cutoff, reconciled (SS2/SS3): T = 2026-08-03 00:00 UTC

### 2.1 Reproducing the original reference numbers (any-fill, no $10 floor)

`corpus.py`'s own `print_reproduction()`, run against the freshly built corpus:

| | got | reference (HANDOFF.md) |
|---|---|---|
| active pairs | 100,361 | 100,361 |
| wallets | 22,154 | 22,154 |
| markets | 3,478 | 3,478 |
| usd | $20,346,612 | $20,346,612 |
| universe (90d) | 207,099 | 207,099 |
| coverage: universe_90d | 89.91% pairs / 94.60% usd | 90% / 95% |
| coverage: same_market | 22.07% / 51.34% | 22% / 51% |
| coverage: same_event | 30.11% / 62.47% | 30% / 62% |

**Exact reproduction** on every headline number. This confirms `fills.parquet`/`markets.parquet`
still match what the reference numbers were computed from, and that the candidate-generation SQL
(same-market/same-event, 90-day windows, open-market join) reimplements the original design
correctly.

One number does **not** match: **open markets got 3,098, reference 2,910** -- this is a
deliberate, documented correction (2.3), not a discrepancy.

### 2.2 The $10-floor version (original, all-fill definition)

| | pairs | wallets | markets | usd |
|---|---|---|---|---|
| active, >=$10, all fills | 47,011 | 10,202 | 3,167 | $20,164,581 |

Coverage (pairs / usd): universe_90d 92.44%/94.65%, same_market 29.34%/51.66%, same_event
38.80%/62.84%, same_series 43.90%/66.72%, same_topic 10.20%/27.42%.

### 2.3 The corrected numbers: taker gross as the primary target, NULL-`start_at` fix

**Why `open_markets` changed (2,910 -> 3,098).** `start_at IS NULL` on 3,835/56,073 markets
(6.8%); the original query's `start_at <= T` silently excludes every one of them regardless of
whether they were actually trading. Audited directly: of the 3,828 NULL-`start_at` markets with
any fill in the dataset, **3,792 (99.1%) had their first fill before T=2026-08-03**, i.e. they
were open in every sense that matters except a missing metadata field. Fix, in `corpus.py`'s
`open_markets`: a NULL-`start_at` market counts as started-by-T if it has a fill at or before T.
This never invents a start date; it only stops a missing field from vetoing observed activity.
Net effect: +188 markets now correctly counted as open at T (2,910 -> 3,098).

**Reconciling 3,478 traded vs 2,910/3,098 eligible** (`market_reconciliation()` in `corpus.py`,
run for real inside `build_cutoff`):

| | count |
|---|---|
| traded in (T, T+7d] | 3,478 |
| open-eligible at T (post-fix) | 3,098 |
| intersection | 2,656 |
| open but dormant (eligible, zero trades that week) | 442 |
| traded but not open, of which: | 822 |
| &nbsp;&nbsp;started after T (correctly excluded -- genuinely new) | 780 |
| &nbsp;&nbsp;resolved by T per current record | 0 |
| &nbsp;&nbsp;ended (`end_at<=T`) by T per current record | 12 |
| &nbsp;&nbsp;NULL `start_at`, first fill also after T (same category as "started after T", via the fallback path) | 30 |

780 + 0 + 12 + 30 = 822, fully reconciled (the 30-market residual was found by checking directly
for NULL-`start_at` traded-not-open markets whose first fill is *also* after T -- they are
correctly excluded, just not visible under the three original flags because `NULL > T` is SQL
`NULL`, not `FALSE`, and silently drops out of a `NOT(...)` complement check). The 12
`ended_by_T` markets are the one genuinely suspicious bucket -- a market trading after its
recorded `end_at` is either a late settlement fill or a metadata field that was extended after
the fact (see 3, metadata availability); 12 out of 3,478 (0.35%) is small enough not to change
any headline number this phase, but is flagged as a live risk for `end_at`-dependent price/
outcome tests later (SS7).

**Taker-primary coverage** (canonical activity definition: `taker_gross_usd_7d >= $10`):

| | pairs | wallets | markets | taker usd |
|---|---|---|---|---|
| any taker fill | 61,524 | 17,138 | 3,478 | $9,694,037 |
| >= $10 taker | 29,062 | 7,767 | 3,059 | $9,582,070 |

Coverage (pairs / usd, >=$10 taker floor): universe_90d 90.74%/93.10%, same_market
27.09%/48.94%, same_event 35.34%/59.59%, same_series 42.03%/64.40%, same_topic 10.84%/28.51%,
**any systematic candidate source (union) 48.14%/68.42%**.

**Excluded sub-threshold taker $:** $111,967, **1.16% of total taker $ traded** in the window
(SS4: "if using a $10 threshold... report excluded dollars" -- done).

Side-by-side, the taker-primary numbers are smaller than the all-fill ones by design (taker
gross is 47.6% of all-fill gross this week, $9.69M of $20.35M, matching 1.3's maker/taker
breakdown) -- fewer pairs clear a $10 floor on taker-only $ than on all-fill $, and that gap is
now visible and logged per cutoff (`cutoffs.json`'s `active_taker_10` block), not hidden inside a
single blended number.

### 2.4 The declared candidate population, and what it does *not* contain

The corpus's rows are the **declared inference population**: `candidates` (union of same-market,
same-event, same-series, same-topic, all restricted to markets open at T) plus a weighted random
tail (2.5 below) -- **5,266,826 rows** for this cutoff, of which 5,068,049 are systematic
candidates and 198,777 are sampled tail. It does **not** contain every real active pair: coverage
above shows the systematic-candidate union reaches 48.1% of taker-active pairs / 68.4% of
taker-active $. This was confirmed directly (not just via the coverage arithmetic) in SS9 gate 2
(Section 5) by joining the corpus's own pairs back against a fresh recomputation of the label
window: the corpus's labels are correct **for the pairs it contains**; it does not claim to
contain every active pair, and the coverage numbers say precisely how much it misses. This is the
"specify the inference population... score the declared candidate population and report its
coverage" requirement from SS3, satisfied by measurement rather than by assumption.

**Where the missed flow goes (exact, `python coverage_exact.py --cutoff 2026-08-03`).** Every
taker-active (>= $10) pair in (T, T+7d] is tagged with the first bucket that applies:

| bucket | pairs | pair % | taker $ | $ % | \|net\| % |
|---|---|---|---|---|---|
| candidate (in the corpus) | 13,990 | 48.1% | 6,556,195 | 68.4% | 71.4% |
| market not open at T (822 markets: 780 started after T, 12 past `end_at`, 30 NULL-start new) | 5,151 | 17.7% | 1,396,188 | 14.6% | 12.9% |
| eligible (universe wallet x open market), missed by candidates | 7,731 | 26.6% | 1,056,673 | 11.0% | 10.8% |
| wallet outside the 90d universe | 2,190 | 7.5% | 573,014 | 6.0% | 4.9% |
| total | 29,062 | | 9,582,070 | | |

"|net| %" is each bucket's share of the sum, over taker-active (wallet, market) pairs, of |that
pair's own taker net|. It is **not** a share of signed market-wide net flow: two wallets that
offset each other inside one market both count in full, although their market-level net is ~0.
The market-level signed view is `oracle_cand` in `evaluate.py` (Spearman across markets of the
candidates' actual net against all-wallet net). Both this and the $ share are reported.

**Coverage must be read on |net| as well as gross (second cutoff, T=2026-01-05).** There candidates reach
only 46.1% of taker $ but **81.6% of |net|**. Wallets outside the universe are 45.1% of taker $
($29.3M of $65.0M) and 7.2% of |net|: 11,631 wallets, 10,191 of them brand-new (first fill after
T, $29.2M), each trading both sides (their |net| is 7.7% of their gross), spread broadly (top 10
wallets = 2.7% of the bucket). Cause unverified (a volume-farming or incentive wave fits the
shape). Such wallets do not exist at T, so no candidate rule can reach them, and they carry little
signed flow. Per-cutoff bucket shares, including |net|, are now logged in `cutoffs.json`
(`coverage_buckets_taker_10_7d`).

103 candidate pairs ($35,932) belong to wallets outside the 90d universe; they come from
same-series candidates, which use full pre-T history. Only the 11.0% "eligible, missed" slice is
something better candidate generation could recover. The 14.6% on markets not open at T cannot be
scored at T at all; it is picked up by re-scoring when a market opens. The 6.0% is wallets with no
finance fill in the prior 90 days.

**Can the random tail estimate the eligible miss? No.** Its HT estimate of eligible-miss taker $ is
$106,816 (SE ~$62k from the sample itself) against an exact $1,056,673. The pair count is roughly
right (3 hits x 3,208 = ~9,600 vs 7,731 true), but missed dollars are heavy-tailed: the average
missed pair is $137, the 3 sampled hits total $33, and ~2.4 expected hits cannot see the large
pairs. The sample SE understates the real error for the same reason. So the **inference
population is the declared candidate set**; predicted consensus is reported as covering ~68% of
taker $ (~71% of |net| flow), measured per cutoff. The tail is kept in the corpus as a
diagnostic (real labels, HT weights) but is not used to train the phase-2 models, which are only
ever applied to candidates, and never to extrapolate missed dollars (see phase2_prereg.md SS3).

### 2.5 Random tail: inclusion probabilities, weights, seeds (SS3)

`corpus.py` draws exactly `K` = 200,000 independent, uniform, with-replacement
`(wallet_id, market_id)` pairs from the full `universe x open_markets` grid (size `M`), drops
duplicate draws, anti-joins away any draw that collides with a systematic candidate, and keeps
**every** survivor. For T=2026-08-03:

| quantity | value |
|---|---|
| seed | 20260803 (`YYYYMMDD` of the cutoff -- deterministic, reproducible) |
| grid size M (universe x open_markets) | 641,592,702 |
| draws K (fixed) | 200,000 |
| unique non-candidate draws kept | 198,777 |
| exact inclusion probability p_incl = 1-((M-1)/M)^K | 3.116757e-04 |
| sample_weight (Horvitz-Thompson, = 1/p_incl) | 3,208.46 |
| cross-check: non-candidate grid / tail rows | 3,202.20 (0.2% apart) |

**Correction after review (CC1.1).** The first version of this section reported K = 229,999, 200,000
kept, weight 2,790.05 vs 3,182.62 (14% apart). That gap was a bug, not an approximation error: the
sampler over-drew, anti-joined, then cut to 200,000 with `LIMIT` and no `ORDER BY`. Keeping a
subset of the survivors means the real inclusion probability was not `1-((M-1)/M)^K`, and which
subset DuckDB returned varied between runs on 8 threads (the leak test hid this because it only
compared pairs common to both builds). Now `K` is fixed, every survivor is kept, the two weights
agree to 0.2%, and the leak test also requires the two builds' pair sets to be identical (gate 1).

Every random-tail row gets one constant weight (verified: the on-disk `sample_weight` among
`c_random` rows is the single value 3208.4635..., equal to the logged HT weight) because the
sampler draws i.i.d. uniformly over the *whole* grid. **Sampled pairs keep real labels:** of the
198,777 tail pairs, 3 are genuinely active by the taker/$10 definition ($33 total), taken from the
same `LEFT JOIN labels lb` used for candidate rows; no code path forces a random pair's label to
zero.

---

## 3. Metadata availability audit (SS2/SS9)

`stage_a/schema.sql`'s `markets` table is **one row per market**, overwritten in place
(`updated_at timestamptz DEFAULT now()`), with **no history table**. Every field `corpus.py`
reads is therefore the *current* (as of the last Stage A refresh) value; there is no way, from
this data alone, to ask what a field read at an earlier point in time. Per field
(`checks.py: metadata_audit()`):

| field | status | note |
|---|---|---|
| `question`, `condition_id`, `slug`, `outcomes` | immutable | set at creation; not edited after fills exist |
| `start_at` | immutable in principle, 6.8% NULL | handled by the has-a-fill-by-T fallback (2.3), not fabricated |
| `event_slug` / event membership | presumed stable, low risk | re-grouping post-launch is rare and unverifiable from one snapshot |
| **`tags` / `primary_tag`** | **MUTABLE, unverified** | Gamma tags can be edited post-launch; no version history exists, so `primary_tag` and same-topic candidates use TODAY's tags, not necessarily T's |
| **`fee_rate`** | **MUTABLE, unverified** | reflects the schedule checked against docs.polymarket.com on 2026-09-25 (ML_PLAN.md Appendix A); not confirmed as what applied at earlier cutoffs |
| **`end_at`** | **MUTABLE, highest risk** | Polymarket can extend a close date; the 12 markets trading past their recorded `end_at` (2.3) are the closest available cross-check, and are small but nonzero |
| `resolved_at` / `payouts` | immutable once set | resolution is final; skill features already gate on `resolved_at <= T` |
| `volume_usd` | **not used as a feature** | excluded deliberately -- current-cumulative and known (per CLAUDE.md) to overstate long shots 20-30x |

No field is silently treated as historically exact. `tags`/`primary_tag` and `end_at` are carried
into the corpus with this limitation documented, not fixed -- fixing them needs either a Gamma
history endpoint (network, disallowed this phase) or point-in-time snapshots Stage A does not
currently keep.

---

## 4. Corrected target definitions, verified on hand-worked examples (SS4/SS9)

`test_aggregation.py`, no model, no network, pure arithmetic:

| case | old formula (gross x direction) | true net | \|error\| |
|---|---|---|---|
| 1. $1,000 bought + $900 sold, one wallet | +190.00 | +100.00 | 90.00 (90% of true net) |
| 2. Neutral pair, two wallets, +$500/-$500 | +0.00 | +0.00 | 0.00 (exact) |
| 3. Size correlated with direction ($1,000 on YES days, $100 on NO days, P(YES)=0.5) | +0.00 | +450.00 | 450.00 (100% of true net) |

Case 1 shows the original `P(active)*E[gross|active]*(2*P(YES|active)-1)` formula cannot recover
a small net from two large, partially-offsetting legs, because it multiplies the wrong base
(gross, both legs) by a direction probability. Case 2 shows the flaw is *not* in summing across
wallets -- per-wallet net aggregation is fine when each wallet's own net (not its gross) is used.
Case 3 shows the formula fails even for a single wallet with no offsetting legs at all, whenever
size and direction are correlated (`Cov(size, sign) != 0`), because `E[size]*E[sign] !=
E[size*sign]`. All three are exactly the three failure modes SS4 names (ignoring neutral
activity, gross-vs-net, dependence between direction and size). `corpus.py`'s label columns
(`taker_net_yes_usd_7d`/`_24h`) are a direct per-(wallet,market) signed sum -- exactly the
quantity `E[net_taker_usd | active]` in the corrected formula needs to be fit against -- not a
gross-times-sign product, so this failure mode does not apply to the corpus itself; it applies to
the *old consensus formula* that a future model must not reintroduce at aggregation time.

---

## 5. SS9 gates, run against T = 2026-08-03 (`python checks.py`)

**Gates 1-6 PASS; gate 7 is documented, not verified** (historical tags / fee_rate / end_at are today's values). Two gates initially failed and were fixed as part of this phase (the
failures were bugs in the *check*, not in `corpus.py` -- both are recorded here since finding and
fixing them is itself part of "run the checks with evidence"):

| # | gate | result | evidence |
|---|---|---|---|
| 1 | **Leak test** -- rebuild from fills truncated at ts<=T, every feature column identical | **PASS** | Pair sets identical (0 pairs only in the full build, 0 only in the truncated build), 5,266,826 common pairs, **0 mismatched rows** across every non-label column. **Tightened after review:** the first version compared common pairs only and passed with 5,068,113 common of 5,268,049 -- i.e. ~200k random-tail pairs differed between the two builds, which was the non-deterministic `LIMIT` bug in 2.5. |
| 2 | **Label totals** -- independent Postgres reproduction | **PASS** (after a real fix) | Raw-tape totals: Postgres and DuckDB/parquet agree exactly (337,151 fills, 22,154 wallets, 3,478 markets, $20,346,612, both any-fill and taker). Restricted to the corpus's own 5,266,826 (wallet,market) pairs (its declared candidate population, not the full active universe -- see 2.4), a fresh independent recomputation matches the corpus's own label columns exactly: 23,714 any-fill active pairs / $14,152,739, 13,993 taker-active pairs / $6,556,229, both floors. **Initial failure and fix:** the first run compared the corpus's row totals against the *full* active-pair universe (47,011 / 29,062 pairs) and failed, because the corpus by design only scores its ~48%-of-pairs candidate population -- that was a flaw in the check, not the corpus; fixed by semi-joining the fresh recompute to the corpus's own pairs before comparing. |
| 3 | **Spot check**, >=5 wallets incl. maker-heavy and mixed-direction | **PASS** (after a real fix) | 5 wallets: 2 maker-heavy (`maker_share` 0.898 and 1.000), 2 mixed-direction (pair fills split across both sides, `maker_share` 0.657/0.787 — not one-way bettors), 1 plain. `fills_90d`, `usd_90d`, `maker_share`, `taker_gross_usd_7d`, `taker_net_yes_usd_7d` all match a fresh from-scratch recomputation off `fills.parquet` exactly. **Initial failure and fix:** the first run recomputed `maker_share` over a 90-day window and compared it against the corpus's `maker_share`, which is a **lifetime** (all pre-T history) figure by design -- 4/5 wallets "mismatched" for that reason alone; fixed by recomputing over the same lifetime window the corpus uses. |
| 4 | **Sanity** -- no NaN/Inf, label rates, candidate mix | PASS | 5,266,826 rows, 0 NaN/Inf columns. `active_any_7d` 0.4503%, `active_taker_7d` 0.2657%. Two-sided (active, direction NULL) rate: 0.0956% of any-fill-active, 0.0197% of taker-active. Row mix: market 3.73%, event 19.43%, series 56.00%, topic 28.54%, random 3.77% (rows can carry >1 flag, so these do not sum to 100%). |
| 5 | **Boundary check** (new gate; no direct equivalent in the original 4-check list) | PASS | 7d label fills observed in `2026-08-03 00:00:05 .. 2026-08-09 23:59:58`, inside `(T, T+7d]`. 24h label fills in `2026-08-03 00:00:05 .. 2026-08-03 23:59:57`, inside `(T, T+24h]`. A sample of feature-side fills has max ts exactly `T` (`2026-08-03 00:00:00`), never after. |
| 6 | **Dedup / sampled-positives / weights** (new gate) | PASS | 0 duplicate (wallet,market) rows in the output. 0 random pairs overlap a systematic candidate (clean anti-join). 3 of the 198,777 sampled tail pairs are genuinely active with real taker labels ($33 total) -- confirmed, not forced negative. The on-disk `sample_weight` (3208.4635...) equals the logged exact HT weight. |
| 7 | **Metadata / learned-transform availability audit** (new gate; SS9 explicitly separates this from the leak test) | DOCUMENTED, NOT VERIFIED: the gate passes on "every field's status is stated". Today's `tags`/`fee_rate`/`end_at` still enter every historical cutoff, so leakage through them is possible and is not ruled out. `checks.py` now prints it this way. | Full field-by-field table in Section 3: `tags`/`primary_tag`, `fee_rate`, and especially `end_at` are flagged MUTABLE/unverified with no history table to check against; nothing is silently assumed historically exact. No learned text transform is fit in phase 1 (`series_key`/`primary_tag` are fixed regexes/rules, not fit on data), so there is no train/test leakage risk from that specific sub-clause yet -- flagged for when a text embedding is introduced later. |

### Runtime, memory, output size (SS9: "do not assume tens of millions of rows train in minutes")

Measured directly (`corpus.build_cutoff`, instrumented with `psutil`, one cutoff, this machine):

| | value |
|---|---|
| wall-clock build time, one cutoff | 46.7s (plain CLI run) -- 73.2s (same build, instrumented with a `psutil` polling thread active, higher system load) |
| peak process RSS during the build | **3.74 GB** |
| `PRAGMA memory_limit` setting | 3 GB |
| output rows | 5,266,826 (post-fix; 5,268,049 before) |
| output file size | 382,098,908 bytes (364.4 MiB, post-fix) |
| output columns | 69 |
| full `checks.py` run (all 7 gates, incl. a second full cutoff rebuild for the leak test) | 167s |
| after review: `memory_limit` default lowered to 2GB, override with `STAGE_C_DUCKDB_MEM` / `STAGE_C_DUCKDB_THREADS` | -- |
| post-fix rebuild, 2GB / 8 threads | 162s |
| post-fix `checks.py`, 1GB / 4 threads (box had ~1 GB available; DuckDB spills to `data/tmp`, results identical) | 611s |

**One finding worth flagging directly:** `PRAGMA memory_limit='3GB'` caps DuckDB's own buffer-
manager budget, **not total process RSS** -- observed peak RSS (3.74 GB) exceeded the pragma by
~25%, from Python/pandas/numpy overhead (the random-sampling step round-trips through a pandas
DataFrame) and parquet mmap accounting sitting outside DuckDB's tracked budget. On a machine with
"~16 GB RAM and only ~3 GB free" (per the original task brief), a single cutoff's peak already
exceeds the stated free-memory budget by ~0.7 GB. This did not cause a failure in this run, but a
50-cutoff `--all` build run back-to-back, or run alongside another memory-hungry process, is a
real risk worth re-checking before the full build (Section 7, open question).

---

## 6. Deviations from the letter of the spec, and why

1. **Same-topic candidates require >= $500 of 90-day $ in the tag**, not just the plan's bare
   >=20% share (pre-existing deviation, kept and re-verified this phase: 204,448/207,099
   universe wallets, 98.7%, clear a bare 20% share with no floor, since most wallets trade in
   only one or two markets -- "20% of $ in one tag" is true of nearly the whole universe by
   construction otherwise). Documented in `corpus.py`'s module-level comment with the measured
   trade-off (95% of unique-$ recall retained for 15% of the row count).
   **Re-tested on a second season (CC1.1, `python topic_floor_check.py`), on taker-active $:**
   the floor keeps 90.2% (2026-01-05) and 85.9% (2026-08-03) of the taker $ that only topic
   reaches, which costs 0.2-0.3 points of total taker-$ coverage (46.3 -> 46.1%, 68.7 -> 68.4%)
   while adding 1.04M / 1.36M rows instead of 7.31M / 9.39M. Floor kept at $500. (The earlier
   95% was on all-fill $.)
2. **`open_markets` NULL-`start_at` fallback** (2.3) -- a correction, not called for verbatim by
   ML_PLAN.md, required by ML_AGENT_INSTRUCTIONS.md SS2's "document the handling of... missing
   metadata."
3. **Candidate-source coverage numbers use unrestricted 90-day/lifetime history** (does this
   wallet's past include market/event m, at all, ever, within the window), while candidate
   *generation* additionally restricts to markets open at T (only a tradeable market can be a
   real candidate for the next 7 days). Both are computed and clearly labelled; conflating them
   would either overstate recall (unrestricted) or make the reference-number reproduction in 2.1
   impossible to match (restricted).
4. **Exact-duplicate fills are not removed** (1.2) -- measured, small, decision documented, not
   silently corrected, so the SS2 reproduction stays comparable to the original reference
   numbers (themselves computed from the undeduplicated tape).
5. **`fee_rate`, `tags`/`primary_tag`, `end_at` are carried at their current values** with no
   historical version available (Section 3) -- used, not excluded, because excluding them removes
   real information (e.g. `fee_rate` barely changes; `end_at` mismatches only 12/3,478 markets
   this cutoff) and because SS2 permits "document limitations" as an alternative to exclusion.

---

## 7. Open questions for review before the full corpus

**Review answers (CC1.1, 2026-09-26; standing unless the user objects):** 1 -- defer dedup; add
`tx_hash` at the next re-export so duplicates can be dropped by key. 2 -- maker flow stays an
auxiliary column, not a second target. 3 -- already logged per cutoff
(`market_reconciliation.traded_not_open_ended_by_T` in `cutoffs.json`); watch it during `--all`.
4 -- yes, re-test the $500 topic floor on one cutoff from a different season before `--all`.
5 -- moot: the 14% gap was the `LIMIT` bug (2.5); the weights now agree to 0.2% and both stay
logged. 6 -- `memory_limit` default lowered to 2GB and made configurable
(`STAGE_C_DUCKDB_MEM`, `STAGE_C_DUCKDB_THREADS`); run `--all` a few cutoffs at a time and check
headroom.

1. Is the ~1% exact-duplicate-row rate (1.2) worth fixing in `pull_fills.py`/`export.py` before
   the full 50-cutoff build, or is it small enough to defer to a later data-quality pass?
2. The maker/taker relationship is NOT stable across horizons (nearly neutral over 3 years,
   reinforcing over one week, 1.3) -- should `maker_net_yes_usd_7d`/`_24h` be promoted from an
   auxiliary column to an explicit second target, given SS1 only asks that it be kept
   "separately," not that it be modelled?
3. The 12-market `end_at`-exceeded anomaly (2.3) is small now; is it worth a dedicated check
   (real trades observed after `end_at`) logged per cutoff once the full walk-forward build
   starts, in case it grows on markets with rolling/rescheduled close dates?
4. `same_topic`'s $500 floor (deviation 1, Section 6) was tuned on this single cutoff; does it
   need re-validating on a cutoff from a different part of the year before being treated as
   settled?
5. HT sample weight vs the old K/M approximation differ by 14% at this cutoff's grid size --
   should every future cutoff log both (as now) so a drift in that gap over the year is visible?
6. Peak process RSS for one cutoff (3.74 GB) already exceeds `PRAGMA memory_limit` (3 GB) and the
   machine's stated ~3 GB free (Section 5) -- is a lower memory_limit, an explicit `del`/GC
   between temp tables, or a smaller random-sample batch needed before running `--all` over 50
   cutoffs unattended, versus building a few cutoffs at a time and checking headroom?
