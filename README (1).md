# Flexi-Cap Portfolio Optimizer: multi-stage framework (v4, real data)

Dissertation title: "Design and Development of a Multi-Stage Quantitative Portfolio Optimization Framework for
Mutual Fund Selection and Dynamic Multi-Asset Allocation Using Monte Carlo Simulation".
Research prototype by Vishal Singh. Not investment advice.

Investable asset classes: equity (flexi-cap fund sleeve), gold and debt. There is no cash asset class.

## Stages and where they live
| Stage | Content | Code |
|---|---|---|
| 1 Fund evaluation | 12 Direct-Growth Flexi Cap schemes; CAGR, volatility, Sharpe, Sortino, max drawdown, beta, alpha on own window and on the common window | `universe.py`, `data_fetcher.py`, `fund_metrics.py` |
| 2 Constrained optimisation | SLSQP, fund weights 3-25%, sum 1, 10% ceiling on the complete portfolio (equity sleeve, debt, gold); independent verification in the API | `optimizer.py`, `assets.py`, `verify.py` |
| 3 Dynamic allocation | Nifty 50 P/E and P/B z-score (point-in-time), 70% neutral equity, 50-90% range, debt/gold split by SLSQP with 3% floors | `optimizer.py`, `assets.py` |
| Historical scenario | Actual daily Nifty TRI, G-Sec index and gold on common dates; wealth from 100; drawdown at every observation | `scenario.py`, `perf.py`, `datasets.py` |
| Monte Carlo | Seeded, 10,000 monthly multivariate-normal paths, horizons 1/3/5/10 years | `montecarlo.py` |
| Hypotheses H1-H3 | Fixed verdict rules, block bootstrap, hold-out | `hypotheses.py` |

## What is actual and what is not
| Output | Nature |
|---|---|
| Fund metrics, covariance | Actual NAVs from the bundled, checksummed file `data/cleaned/fund_nav.csv` (set `LIVE_NAV=1` for the live provider) |
| Historical scenario, H1, H3 | Actual daily data. **Not evaluated until the Nifty Composite G-Sec Index levels are supplied** (only the "about" sheet was received) |
| H2 | Evaluated on the real fund data (result: NOT SUPPORTED, see `docs/HYPOTHESES.md`) |
| Debt inputs to optimiser and Monte Carlo | Flagged ASSUMED constants until the debt dataset exists; gold uses historical data |
| Monte Carlo | Simulation, never historical performance; conditional on a short bull-market window |
| Synthetic data | Used only in tests; labelled wherever it could appear |

## Data
`data/raw/` original files, `data/cleaned/` validated CSVs, `data/provenance.json` checksums, `data/DATA_QUALITY_REPORT.md` checks and limitations.
Add the debt series and rebuild: `python tools/ingest_raw.py --raw data/raw --retrieved-on YYYY-MM-DD --debt-file path/to/gsec_levels.csv`, then restart or redeploy the backend (the cache fingerprint includes the data).

## Endpoints
`/health` `/api/funds` `/api/fund-metrics` `/api/data-quality` `/api/data-report` `/api/datasets` `/api/diagnostics`
`/api/optimize?pe=&pb=` (adds `independent_verification`) `/api/frontier` `/api/allocation-history` `/api/scenario`
`/api/hypotheses` `/api/montecarlo[?paths=&seed=&pe=&pb=]` `/api/meta`

## Run
```bash
pip install -r requirements.txt
python app.py                                   # http://localhost:5000
```
Environment: `LIVE_NAV` (0), `STRICT_UNIVERSE` (1), `ALLOW_SYNTHETIC` (0), `CACHE_TTL_HOURS` (24), `DISABLE_CACHE` (0), `PORTFOLIO_DATA_DIR`.
Frontend `API_BASE` (top of the script in `frontend/index.html`) points to the deployed backend.

## Tests
```bash
pip install -r requirements-dev.txt
pytest tests -q
CHARTJS_PATH=/path/to/chart.umd.js python tests/e2e_frontend.py     # headless-browser check
```
Tests use synthetic fixtures (`tests/fakes.py`, `tests/fixture_data.py`) to test logic, never to produce results.
Results of the last run: `docs/TEST_RESULTS.txt`. Other documents: `docs/METHODOLOGY.md`, `docs/MONTE_CARLO.md`, `docs/HYPOTHESES.md`, `docs/DATA_PROVENANCE.md`, `docs/CHANGELOG.md`.
