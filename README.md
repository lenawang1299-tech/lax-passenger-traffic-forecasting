# LAX Passenger Traffic Forecasting

A reproducible Python analysis of monthly passenger traffic across Los Angeles International Airport terminals. The project turns 39,000+ public records into terminal-level time series, compares three forecasting models on months they have never seen, and exports short-term planning estimates.

![Historical traffic and forecast for Terminal 1](figures/terminal_T1_forecast.png)

## Why this project matters

Airport passenger volume affects staffing, concessions, security operations, and facility planning. This project demonstrates an end-to-end analytics workflow: SQL-backed data access, validation, time-series aggregation, interpretable feature engineering, honest backtesting, visualization, and a reusable command-line interface.

## Technical highlights

- Queries a bundled SQLite database containing 39,415 stored rows and removes
  duplicates to produce 7,871 unique analytical records.
- Aggregates transaction categories into terminal-level monthly totals.
- Compares three models: the original trend model, a seasonal-naive baseline, and the current level-and-season model.
- Prevents temporal leakage by evaluating on the latest 12 observed months, and repeats that test from eleven yearly starting points.
- Reports MAE, RMSE, MAPE, and R² for every model instead of presenting forecasts without context.
- Produces a CSV forecast, JSON evaluation metrics, and two charts.
- Includes automated tests for data validity, terminal selection, the seasonal index, and forecast behavior.

## Quick start

```bash
git clone https://github.com/lenawang1299-tech/lax-passenger-traffic-forecasting.git
cd lax-passenger-traffic-forecasting
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
python src/lax_traffic_analysis.py --terminal T1 --months 12
python src/lax_traffic_analysis.py --terminal T1 --backtest   # adds the yearly tests
```

Outputs are written to `outputs/`. To view valid terminal labels:

```bash
python src/lax_traffic_analysis.py --list-terminals
```

## Repository structure

```text
├── src/lax_traffic_analysis.py  # data pipeline, three models, backtests, CLI, and charting
├── tests/test_analysis.py       # automated validation
├── data/lax_passenger_traffic.db  # project snapshot of the public dataset
├── figures/                     # charts shown in this README
├── requirements.txt             # runtime dependencies
└── README.md
```

## Data

The analysis uses the City of Los Angeles Open Data Portal dataset [Los Angeles International Airport – Passenger Traffic by Terminal](https://data.lacity.org/d/g3qu-7q2u). The SQLite file is a project snapshot created from that public source; keeping it in the repository makes the analysis reproducible without an API key.

## The first model failed, and what changed

**First attempt.** The original model fit one straight trend plus sine and cosine seasonality to log passengers over the full history, 2006 to 2023. On the 12 months held out for testing (November 2022 to October 2023) it scored an R² of -2.13 for Terminal 1, which is worse than predicting the average every month.

**Why it failed.** Passenger traffic collapsed in March 2020 and spent three years recovering. A single trend line through that collapse is pulled downward, so the model predicted about 470,000 passengers a month while the real figure was close to 590,000.

**What changed.**

1. **A baseline to beat.** A seasonal-naive forecast (each month repeats the same month a year earlier) was added. The first model lost to it, which showed the problem was the model and not the data.
2. **A model that follows the current level.** The current model multiplies the recent passenger level (the last three months, with seasonality removed) by a month-of-year index. It does not assume any long-run trend.
3. **Seasonality estimated outside the COVID period.** The month-of-year index ignores March 2020 to June 2022, because the collapse and recovery, not the calendar, drove those months. No data is deleted; those months are only left out of the seasonal estimate.
4. **More than one test.** The 12-month test is repeated from eleven starting points (every October from 2012 to 2022) and across nine terminals, so the result does not rest on a single year.

### Terminal 1, last 12 months (never seen in training)

| Model | MAE (passengers) | MAPE | R² |
|---|---:|---:|---:|
| First model: single trend | 115,751 | 18.8% | -2.13 |
| Baseline: seasonal naive | 53,840 | 9.4% | 0.33 |
| **Current: recent level x season** | **43,817** | **7.6%** | **0.54** |

![Holdout months for Terminal 1: actual traffic against the first and current models](figures/terminal_T1_holdout_comparison.png)

### Repeated yearly tests, nine terminals

Median percentage error (MAPE) across terminals T1 to T8 and TBIT, for a 12-month forecast made each October.

| Forecast made in | Single trend | Seasonal naive | Recent level x season |
|---|---:|---:|---:|
| Oct 2012 | 13.7% | 17.2% | 12.4% |
| Oct 2013 | 13.5% | 8.1% | 8.2% |
| Oct 2014 | 9.0% | 9.5% | 8.0% |
| Oct 2015 | 9.4% | 8.7% | 6.1% |
| Oct 2016 | 10.3% | 9.0% | 7.9% |
| Oct 2017 | 15.9% | 11.2% | 3.1% |
| Oct 2018 | 14.5% | 4.2% | 4.5% |
| Oct 2019 | 473.8% | 489.6% | 486.7% |
| Oct 2020 | 73.0% | 124.5% | 42.8% |
| Oct 2021 | 19.7% | 38.4% | 16.2% |
| Oct 2022 | 18.8% | 17.6% | 8.6% |
| **Median, excluding Oct 2019 and Oct 2020** | 13.4% | 11.1% | **8.3%** |

Rerun these with `python src/lax_traffic_analysis.py --terminal T1 --backtest`.

## What the model still cannot do

- **It cannot foresee a shock.** Every model missed by several hundred percent on the forecast made in October 2019, months before COVID. No model built on past traffic alone could have done otherwise.
- **It does not win everywhere.** On the final 12 months it is the most accurate model for eight of nine terminals. For Terminal 2 the original trend model is better (9.0% against 17.2%). In the Terminal 1 yearly tests it is the best model in six of eleven years.
- **It assumes the current level holds.** There is no growth term, so it will lag during a fast recovery or decline. A 7.6% average error on Terminal 1 is still about 44,000 passengers a month.
- **The three-month level window was chosen by comparing three, six and twelve months in these same backtests.** Six months performed almost as well, so the result is not sensitive to that choice, but it was not tuned on separate data.
- **No outside drivers.** Flight schedules, airline capacity, holidays and terminal construction are not included, and the forecast has no prediction intervals.

These estimates are a portfolio demonstration, not operational forecasts.

## Skills demonstrated

Python · pandas · NumPy · scikit-learn · SQLite · matplotlib · pytest · data cleaning · feature engineering · model evaluation · technical communication
