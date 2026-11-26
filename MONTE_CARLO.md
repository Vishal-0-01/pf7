# Monte Carlo simulation

A genuine seeded simulation of the recommended allocation. It is NOT historical performance and NOT a forecast.

* Assets: equity sleeve, debt, gold (three assets, no cash). Monthly steps, multivariate normal returns drawn through a Cholesky factor of the monthly covariance, weights rebalanced annually to the recommended allocation.
* Seed 20260825 (horizon h uses seed + h), 10,000 paths by default (API `paths`, `seed`; capped at 50,000). Same inputs and seed give identical output.
* Horizons 1, 3, 5 and 10 years. Reported per horizon: terminal-wealth percentiles (5, 25, 50, 75, 95), mean, standard deviation, standard error of the mean, probability of loss, maximum-drawdown distribution (mean, probability of exceeding 10% and 20%), and a histogram.
* Parameters: equity sleeve moments from the optimised fund weights and the shrunk fund covariance and returns; debt and gold from `build_parameters`. `parameter_source` says `historical_daily_data` only when every input comes from a dataset, otherwise `partly_assumed_constants` with a per-asset breakdown. Two modes: `base` (shrunk returns) and `historical_unshrunk` (sample means).
* Correctness checks in the test suite: reproducibility, seed sensitivity, single-asset mean and variance against closed form, an independent step-by-step recursion that reproduces the wealth paths to 1e-12, simulated correlations against the input, and hand-built paths for the summary statistics.

## Current real-data run (default, base mode)
Allocation 72.55% equity, 24.45% debt, 3.00% gold. Parameter source: PARTLY ASSUMED (debt = assumed constants, gold = historical daily data 2023-02-23 to 2026-11-19, 871 observations).

| Horizon | P5 | P50 | P95 | P(loss) | P(max drawdown > 10%) |
|---|---|---|---|---|---|
| 1 year | 99.6 | 117.8 | 139.9 | 5.2% | 4.4% |
| 3 years | 121.8 | 163.5 | 218.1 | 0.4% | 15.7% |
| 5 years | 156.1 | 226.7 | 330.4 | 0.01% | 26.5% |
| 10 years | 303.2 | 516.1 | 871.7 | 0.0% | 45.8% |

(terminal wealth from 100; 10,000 paths.)

**How to read this.** The equity inputs come from a 3.75-year common window in which the funds returned roughly 15% to 24% a year. Even after shrinkage the sleeve return input is about 19%. The wealth percentiles are therefore conditional on that bull-market window and are optimistic. A 10-year median of about 5.2x is a consequence of the inputs, not a prediction.
The probability-of-loss figures are small for the same reason. Treat the drawdown and volatility numbers as more informative than the return percentiles. Returns are assumed normal (no fat tails or volatility clustering), so tail risk is likely understated.
The result will be re-run when the G-Sec levels are supplied, so that the debt leg also comes from data.
