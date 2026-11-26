# Methodology (v4, real data)

Investable asset classes: equity (a sleeve of flexi-cap mutual funds), gold and debt. Cash is not an asset class and no cash weight exists anywhere.
No percentages are hardcoded as allocations: every weight below is produced by an optimiser or by the stated valuation rule.

## Stage 1: fund evaluation
For each of the 12 funds the application reports CAGR, volatility, Sharpe (risk-free 6.5%), Sortino, downside deviation, maximum drawdown (at every observation), best and worst day, beta and alpha against the Nifty 50 TRI (overlap only) and a model estimate.
Two windows are shown: the fund's own window (up to 1,260 observations) and the common window of all 12 funds (2023-02-23 to 2026-11-25, 921 returns). Only the common window is used for comparison, covariance and optimisation.
Returns are formed between consecutive observed NAV dates only; gaps over 7 calendar days and moves above 15% are excluded and counted. Nothing is filled.

## Covariance and expected returns
* Fund covariance: sample covariance on the common window, Ledoit-Wolf shrinkage, positive-definiteness check with a variance-preserving repair if needed.
* Fund expected returns: shrunk toward a 12% prior (assumption) after capping extreme sample CAGRs at 30% for estimation (flagged per fund).
* Cross blocks (funds with debt, funds with gold, debt with gold): estimated from actual daily returns on dates where every series is observed, annualised by the actual observations per year, with a positive semi-definiteness check. For an asset with no dataset (debt at present) flagged assumed constants are used and reported in `defensive_parameter_source`.

## Stage 3 first: equity share from valuation
z = mean of the P/E and P/B z-scores. E = clip(0.70 - 0.10 z, 0.50, 0.90), z clipped to [-2, 2] (approved synopsis rule).
z-scores use point-in-time expanding-window statistics (readings up to the decision date only; at least 60 months, otherwise the synopsis constants are the stated fallback). The synopsis constants and a one-month reading lag are run as sensitivities.
No look-ahead: a decision uses only readings dated on or before the decision date; this is tested by corrupting all later data and confirming that earlier decisions do not move.
The P/B series has a break in 2023-09 (see data quality report). If E is pinned at the band edge for many years this should be read with that in mind.

## Debt and gold split
The remaining 1 - E is split by SLSQP variance minimisation on the relevant covariance, with a 3% floor on each of debt and gold. The 3% floor is a design choice to keep both defensive assets in the portfolio. It is binding in the current live run (gold at 3.0%), which means the unconstrained minimum-variance split would have held less gold (this also depends on the assumed debt constants). This is disclosed, not hidden.

## Stage 2: fund weights (SLSQP)
Maximise the regularised sleeve return (HHI concentration and turnover penalties) subject to: total portfolio volatility (equity sleeve, debt and gold with the full covariance) at most 10%, 3% <= fund weight <= 25%, weights sum to 1, E within 50% to 90%.
Resolution order: optimal solution, then minimum-volatility weights, then reduced equity in 0.5 point steps down to the 50% floor; if nothing is feasible the API returns HTTP 422 with details instead of a portfolio that breaks the cap. Every returned portfolio is re-validated by an independent calculation (`verify.py`).
The bounds are justified as follows: 3% minimum so a selected fund is meaningful, 25% maximum to limit single-fund concentration (design choices, not estimates), 10% from the dissertation title and synopsis.

## Historical scenario (actual daily data)
Equity = Nifty 50 TRI, debt = Nifty Composite G-Sec Index, gold = INR spot. The three series are put on their common dates with no filling.
Decision for year Y on 31 Dec of Y-1 with trailing 3-year 3x3 covariance (at least 252 common returns); weights drift during the year and reset at the next decision. The 10% ceiling is applied ex ante by reducing equity in 0.5 point steps (floor 50%); a breach at the floor is recorded, not hidden.
Comparators on identical dates: static 70/20/10 (the synopsis 70/18/10/2 with its 2% cash added to debt because cash was removed), neutral-optimised (valuation-blind, same optimiser at 70%), target-only diagnostic and Nifty 50 TRI.
Conventions: wealth from 100; years = days/365.25; Sharpe = (CAGR - 6.5%) / volatility; drawdown at every observation; no transaction costs or taxes.
The window is the data's common period shortened by the covariance requirement and is disclosed in the output. The equity leg is the TRI, not the optimised fund sleeve, because the funds do not have long enough daily histories.
At present the debt index levels are missing, so this section is built, tested on synthetic fixtures and NOT evaluated on real data.

## Observations, estimates and assumptions
* Observations: data in `cleaned/`.
* Estimates: covariances, shrunk returns, z-score statistics.
* Assumptions: 6.5% risk-free, 12% prior, 3% floors, equity rule constants, assumed debt constants while the debt dataset is missing, normality in the Monte Carlo.
