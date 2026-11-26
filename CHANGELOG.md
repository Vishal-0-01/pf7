# Changelog

## v4 (27 Nov 2026): real datasets
Added
* `tools/ingest_raw.py`: consolidates the year-wise Nifty files, validates (duplicates, gaps, dates, scale checks), keeps raw and cleaned separate, writes provenance with SHA-256 and a data-quality report.
* `assets.py`: three-asset layer (CovModel, cross-asset covariance from actual daily returns, SLSQP debt/gold split, point-in-time valuation statistics).
* Bundled checksummed fund NAV dataset served through the same identity validation as live data.
* Per-fund metrics on both own window and the 12-fund common window; Sortino and downside deviation.
* Scenario comparators: static 70/20/10, valuation-blind neutral-optimised, target-only diagnostic, Nifty 50 TRI; scenario sensitivities.
* Supplementary matched-return minimum-variance comparison for H2; two-sided "comparable return" test.
* `/api/data-report`.
Changed
* Universe reduced to the 12 funds in the supplied NAV file (ICICI and Kotak removed).
* Cash removed entirely from the optimiser, scenario, Monte Carlo, API and frontend. The synopsis static mix 70/18/10/2 becomes 70/20/10 (cash weight added to debt) and is labelled as such.
* Optimisation uses the common observation window (2023-02-23 to 2026-11-25).
* Evaluation window of the scenario is now determined by the data (common dates and a 252-observation covariance minimum), not fixed.
* Valuation z-scores are point-in-time expanding statistics (synopsis constants kept as a sensitivity).
* Cache version 5; the data fingerprint is part of the cache key.
Removed
* All walk-forward references from code, API and docs.
Known gaps
* G-Sec index levels missing: scenario, H1, H3 and the real-data sensitivities are NOT EVALUATED. Debt uses flagged assumed constants in the optimiser and Monte Carlo.

## Earlier versions
v1 to v3: universe and identity validation, covariance repair, scenario and Monte Carlo infrastructure, independent verification. Superseded by v4.
