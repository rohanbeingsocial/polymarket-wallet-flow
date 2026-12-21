# Do Wallet Identities Forecast Order Flow? Pre-Registered Evidence from Polymarket

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25482196.svg)](https://doi.org/10.5281/zenodo.25482196)

Code, evaluation plan and result files for the paper of the same name by Rohan Deogaonkar (`paper/main.pdf`).

**Question.** Can wallet-level forecasts of who will trade, on which side and for how much, summed across wallets, predict weekly net taker flow on Polymarket's finance markets better than a model that sees only market features?

**Answer.** No. The wallet-level models work: 89–93% of next week's traders fall in the model's top 100 per market. But the summed forecast beats the market-only model by only +0.006 Spearman, against a pre-specified bar of +0.05, and both confidence intervals include zero.

## Layout

| Path | What it is |
|---|---|
| `stage_a/` | Data collection from Polymarket's public API into Postgres (`schema.sql`), wallet statistics, LLM wallet labels |
| `stage_b/` | Live dashboard that classifies incoming trades by wallet |
| `stage_c/` | The forecasting study: corpus build, models (`models.py`), evaluation (`evaluate.py`), post-test diagnostics |
| `stage_c/reports/phase2_prereg.md` | **The evaluation plan, with its dated change log**, written before any test score was computed |
| `stage_c/reports/phase2_diagnostic_review.md` | Post-test diagnostics (exploratory) |
| `stage_c/data/` | Result files behind the paper's tables and figures (evaluation records, diagnostics) |
| `stage_d/` | Appendix study: predicting one wallet's next trade minutes ahead |
| `validation/` | Preliminary copy-trading study, domain scan and order-book cost measurement, with the logs the paper cites |
| `paper/` | LaTeX source, figures (`figures/make_figures.py` regenerates them from `stage_c/data`) and the submission checks |

## Reproducing

- **Figures:** `python paper/figures/make_figures.py`, then `cd paper && latexmk -pdf main.tex`.
- **Full pipeline:** this needs the raw trade records, which are not redistributed here. `stage_a/` rebuilds them from Polymarket's public Data API (by market, `/v2/trades?condition_id=`) into a local Postgres database. `stage_c/export.py` and `stage_c/corpus.py` then build the training corpus. A full rebuild takes several hours and tens of GB.
- Python 3.10, DuckDB 1.5, LightGBM 4.6, scikit-learn 1.6, pandas 2.2, NumPy 2.2.

## Notes

- Wallets are pseudonymous. No wallet addresses are included; wallet IDs in the result files are internal integers.
- API keys are read from environment variables (`TYPESAFE_API_KEY`, `JEV_API_KEY`) and are not part of this repository.
- Some modules use a `validation/` → `stage_a/` → `stage_c/` naming history from the project's development. `validation/` was exploratory code.

## Licence

Code: MIT (`LICENSE`). Paper text and figures: CC BY 4.0. The vendored chart libraries in `stage_b/vendor/` keep their own licences.

## Citation

> Deogaonkar, R. (2026). *Do Wallet Identities Forecast Order Flow? Pre-Registered Evidence from Polymarket.* Working paper. https://doi.org/10.5281/zenodo.25482196
