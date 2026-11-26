# Data provenance

| Data | Source as stated | Raw file(s) | Cleaned file | Range | Rows |
|---|---|---|---|---|---|
| Fund NAVs (12 schemes) | TIGZIG daily NAV download (as stated by the project author) | `mfpro_nav_12funds_2026-11-26.csv` | `cleaned/fund_nav.csv` | 2013-01-01 to 2026-11-25 | 29,325 |
| Nifty 50 TRI (gross) | NSE Indices format, annual files; original download site not stated by the supplier | `nifty_2014.csv` ... `nifty_2024.csv` | `cleaned/nifty_tri.csv` | 2014-01-01 to 2024-12-31 | 2,721 |
| Nifty 50 P/E, P/B (monthly) | Downstox (as stated in the file header) | `nifty-50-pe-history.csv` | `cleaned/nifty_valuation.csv` | 1999-01-31 to 2026-11-26 | 335 |
| Gold (INR per troy oz) | User supplied; USD spot x INR/USD; original source not stated | `gold-price-history.csv` | `cleaned/gold.csv` | 2010-05-07 to 2026-11-19 | 3,536 |
| Debt (Nifty Composite G-Sec Index) | NOT SUPPLIED (only an "about" sheet) | `NIFTY-COMPOSITE-G-SEC-INDEX-about.csv` | none | n/a | n/a |

`data/provenance.json` holds, per cleaned dataset: file, source, retrieval date (2026-11-27), SHA-256, range, row count and the SHA-256 of each raw file it was built from.
The loader recomputes the checksum on every start and rejects a file that no longer matches. The data fingerprint is part of the cache fingerprint, so changed data cannot be served from a stale cache.
The bundled NAV file is served through the same scheme-identity validation as live data (scheme code, name, plan, option and category). `LIVE_NAV=1` forces the live provider instead.

Model constants that are ASSUMPTIONS, not data: risk-free rate 6.5%, the 12% long-run equity prior used for return shrinkage, the equity rule (70% neutral, slope 0.10, band 50% to 90%, from the approved synopsis), the 3% floors on debt and gold and the assumed debt constants used only while the debt dataset is missing (return 7.5%, volatility 4%, correlation with equity -0.10).
The basis for each must be argued in the dissertation. They are flagged as assumed wherever they enter a result.
See `data/DATA_QUALITY_REPORT.md` for all checks and known issues.
