PY ?= python

.PHONY: all data explore backtest forecast refresh app test lint

all: data explore backtest forecast test

# Download a dated snapshot (not committed), clean it, build monthly series, scheduled ranges and the price index.
data:
	$(PY) src/download.py
	$(PY) src/quality_checks.py
	$(PY) src/scheduled.py
	$(PY) src/download_cpi.py
	$(PY) src/download_zcta.py
	$(PY) src/plots.py

# Milestone 2: decomposition, venues versus sales per venue, product mix.
explore:
	$(PY) src/explore.py
	$(PY) src/explore_plots.py

# Milestones 3 and 4: rolling backtests (about 13 minutes). The holdout year is never used here.
backtest:
	$(PY) src/backtest.py
	$(PY) src/backtest_plots.py
	$(PY) src/advanced.py
	$(PY) src/advanced_plots.py

# Milestone 5: holdout scored once, 2027 forecast, planning calendar, alcohol-only check.
forecast:
	$(PY) src/final.py
	$(PY) src/final_plots.py
	$(PY) src/robustness.py

# Monthly refresh: new filings, updated live forecast in data/live/, forecast check. Runs on the 21st
# of each month in GitHub Actions; the study's own files are not touched.
refresh:
	$(PY) src/live.py

app:
	streamlit run app/streamlit_app.py

test:
	pytest -q

lint:
	ruff check src tests app
