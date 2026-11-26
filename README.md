# data/

* `raw/`      the original files exactly as supplied (never edited).
* `cleaned/`  consolidated and validated CSVs written by `tools/ingest_raw.py` (`nifty_tri`, `nifty_valuation`, `gold`, `fund_nav`; `debt` once supplied).
* `provenance.json`          source, retrieval date, row counts, date range and SHA-256 of every cleaned file and of the raw files it came from. The application re-computes each checksum on load and refuses a file that no longer matches.
* `data_quality_report.json` machine-readable validation results. Human-readable version: `DATA_QUALITY_REPORT.md`.

Rules: no value is interpolated, forward-filled or fabricated. A missing dataset is reported as missing and the dependent result is reported as NOT EVALUATED.

Rebuild (idempotent):
```
python tools/ingest_raw.py --raw data/raw --retrieved-on YYYY-MM-DD [--debt-file path/to/gsec_levels.csv]
```
The debt file needs a date column and an index level column (`Close`, `Index Value`, `Value`, or `Closing Index Value`).
Not supplied so far: Nifty Composite G-Sec Index levels (only the "about" sheet was received).
