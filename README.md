# LAX Passenger Traffic Forecasting

A reproducible Python analysis of monthly passenger traffic across Los Angeles International Airport terminals. The project turns 39,000+ public records into terminal-level time series, evaluates a seasonal trend model with a chronological holdout, and exports short-term planning estimates.

![Historical traffic and forecast for Terminal 1](figures/terminal_T1_forecast.png)

## Why this project matters

Airport passenger volume affects staffing, concessions, security operations, and facility planning. This project demonstrates an end-to-end analytics workflow: SQL-backed data access, validation, time-series aggregation, interpretable feature engineering, honest backtesting, visualization, and a reusable command-line interface.

## Technical highlights

- Queries a bundled SQLite database containing 39,415 stored rows and removes
  duplicates to produce 7,871 unique analytical records.
- Aggregates transaction categories into terminal-level monthly totals.
- Models trend and annual seasonality using sine/cosine calendar features.
- Prevents temporal leakage by evaluating on the latest 12 observed months.
- Reports MAE, RMSE, and R² instead of presenting forecasts without context.
- Produces a CSV forecast, JSON evaluation metrics, and presentation-ready chart.
- Includes automated tests for data validity, terminal selection, and forecast behavior.

## Quick start

```bash
git clone https://github.com/lenawang1299-tech/lax-passenger-traffic-forecasting.git
cd lax-passenger-traffic-forecasting
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
python src/lax_traffic_analysis.py --terminal T1 --months 12
```

Outputs are written to `outputs/`. To view valid terminal labels:

```bash
python src/lax_traffic_analysis.py --list-terminals
```

## Repository structure

```text
├── src/lax_traffic_analysis.py  # data pipeline, model, CLI, and charting
├── tests/test_analysis.py       # automated validation
├── data/lax_passenger_traffic.db  # project snapshot of the public dataset
├── figures/                     # charts shown in this README
├── requirements.txt             # runtime dependencies
└── README.md
```

## Data

The analysis uses the City of Los Angeles Open Data Portal dataset [Los Angeles International Airport – Passenger Traffic by Terminal](https://data.lacity.org/d/g3qu-7q2u). The SQLite file is a project snapshot created from that public source; keeping it in the repository makes the analysis reproducible without an API key.

## Modeling choices and limitations

The model is intentionally interpretable: a linear trend plus cyclical month-of-year features, fit on `log1p(passengers)`. Performance is assessed using a chronological holdout rather than a random split.

These estimates are a portfolio demonstration, not operational forecasts. The model does not include flight schedules, airline capacity, holidays, terminal construction, macroeconomic conditions, or structural disruptions such as COVID-19. A production version would use rolling-origin cross-validation, external drivers, prediction intervals, and explicit structural-break handling.

## Skills demonstrated

Python · pandas · NumPy · scikit-learn · SQLite · matplotlib · pytest · data cleaning · feature engineering · model evaluation · technical communication
