# Hypotheses and results

Verdicts are computed by `hypotheses.py` from the data. Nothing is declared supported without a calculation.

## Status on the supplied data

| Hypothesis | Test | Result |
|---|---|---|
| H1: dynamic allocation Sharpe > static 70/20/10 | Historical scenario, paired moving-block bootstrap (block 21 days, 2,000 resamples, seed 20260825) | NOT EVALUATED. Needs the Nifty Composite G-Sec Index levels, which were not supplied. |
| H2: optimised sleeve volatility < equal-weight sleeve volatility with comparable return | Ex-ante, realised in-sample and single-split hold-out on the 12 funds | NOT SUPPORTED (details below). |
| H3: dynamic maximum drawdown < Nifty 50 TRI | Historical scenario, bootstrap interval on the difference | NOT EVALUATED (same missing dataset). |

## H2 in detail (real fund data, common window 2023-02-23 to 2026-11-25)
Comparable return means an absolute difference of at most 1.0 percentage point (assumption, two-sided).

| Measure | Optimised | Equal weight |
|---|---|---|
| Ex-ante volatility (in-sample) | 13.72% | 13.06% |
| Ex-ante expected return | 19.37% | 18.24% |
| Realised volatility (in-sample, 921 obs) | 13.64% | 12.98% |
| Hold-out volatility (fit 2023-02-23 to 2025-01-10, test 2025-01-13 to 2026-11-25, 461 obs) | 13.87% | 13.73% |

The optimised sleeve has HIGHER volatility than equal weight on all three views, and its expected return is 1.1 points higher, outside the 1.0 point tolerance. H2 is NOT SUPPORTED.
Reason: Stage 2 maximises return under a portfolio-level 10% volatility cap; it does not minimise sleeve volatility. With an average pairwise correlation near 0.90 there is also little diversification to exploit.
Supplementary finding (not the formal test): a minimum-variance sleeve constrained to the equal-weight sleeve's expected return (18.24%) has volatility 11.70% in-sample (equal weight 13.06%) and 11.93% in the hold-out (equal weight 13.73%). So a lower-volatility sleeve at comparable return exists in these data, but it is not the portfolio the return-maximising optimiser selects. This is reported as a design observation, not as support for H2.

## Reporting rules
* A verdict of SUPPORTED needs the stated test to pass; a point difference with a bootstrap interval containing zero is reported as "directionally supported (not statistically significant)".
* H1 and H3 results on real data will be reported exactly as produced after the debt series is added, including a negative outcome.
* Sensitivities (synopsis z constants, one-month lag, slopes 0.05 and 0.15, valuation-blind comparator) are computed with the same pipeline and reported alongside.
* On synthetic test fixtures the pipeline returns both positive and negative verdicts; those fixtures are never shown as results.
