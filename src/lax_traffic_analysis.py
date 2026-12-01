"""Analyze and forecast monthly passenger traffic at LAX terminals.

Three forecasting models are compared on data they have not seen:

* ``trend``            the first attempt: one linear trend plus annual sine/cosine
                       terms, fit on log passengers over the whole history.
* ``seasonal_naive``   a baseline: each month repeats the same month one year earlier.
* ``level_seasonal``   the current model: the recent passenger level multiplied by a
                       month-of-year index, with the COVID period left out of the index.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "lax_passenger_traffic.db"

# Months whose seasonal pattern was distorted by the COVID collapse and recovery.
# They are excluded when the month-of-year index is estimated, never from the data.
SHOCK_START = pd.Timestamp("2020-03-01")
SHOCK_END = pd.Timestamp("2022-06-01")
# Number of most recent months used to estimate the current passenger level.
LEVEL_MONTHS = 3
MODEL_NAMES = ("trend", "seasonal_naive", "level_seasonal")


def load_traffic(database: Path = DEFAULT_DATABASE) -> pd.DataFrame:
    """Load validated passenger records from the bundled SQLite database."""
    if not database.exists():
        raise FileNotFoundError(f"Database not found: {database}")
    with sqlite3.connect(database) as connection:
        frame = pd.read_sql_query(
            """SELECT terminal, report_period, passenger_count
               FROM passenger_traffic""",
            connection,
        )
    frame["report_period"] = pd.to_datetime(
        frame["report_period"], format="%Y %b %d %I:%M:%S %p", errors="coerce"
    )
    frame["passenger_count"] = pd.to_numeric(frame["passenger_count"], errors="coerce")
    frame = frame.dropna().drop_duplicates()
    frame = frame[frame["passenger_count"] >= 0].copy()
    return frame.sort_values("report_period").reset_index(drop=True)


def monthly_traffic(frame: pd.DataFrame, terminal: str) -> pd.DataFrame:
    """Aggregate all traffic categories into monthly totals for one terminal."""
    subset = frame.loc[frame["terminal"].str.casefold() == terminal.casefold()].copy()
    if subset.empty:
        choices = ", ".join(sorted(frame["terminal"].unique()))
        raise ValueError(f"Unknown terminal '{terminal}'. Available terminals: {choices}")
    monthly = (
        subset.set_index("report_period")["passenger_count"]
        .resample("MS")
        .sum()
        .rename("passengers")
        .reset_index()
    )
    monthly["time_index"] = np.arange(len(monthly))
    return monthly


def _future_frame(monthly: pd.DataFrame, months: int) -> pd.DataFrame:
    dates = pd.date_range(
        monthly["report_period"].max() + pd.offsets.MonthBegin(), periods=months, freq="MS"
    )
    return pd.DataFrame(
        {"report_period": dates, "time_index": np.arange(len(monthly), len(monthly) + months)}
    )


# --------------------------------------------------------------------------- models


def _trend_features(frame: pd.DataFrame) -> pd.DataFrame:
    month = frame["report_period"].dt.month
    return pd.DataFrame(
        {
            "trend": frame["time_index"],
            "month_sin": np.sin(2 * np.pi * month / 12),
            "month_cos": np.cos(2 * np.pi * month / 12),
        },
        index=frame.index,
    )


class TrendModel:
    """First attempt: log-linear trend with annual sine/cosine seasonality."""

    name = "trend"

    def fit(self, monthly: pd.DataFrame) -> "TrendModel":
        self._model = TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), LinearRegression()),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        self._model.fit(_trend_features(monthly), monthly["passengers"])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.maximum(0, self._model.predict(_trend_features(frame)))


class SeasonalNaiveModel:
    """Baseline: each month repeats the same calendar month of the last observed year."""

    name = "seasonal_naive"

    def fit(self, monthly: pd.DataFrame) -> "SeasonalNaiveModel":
        last_year = monthly.tail(12)
        self._by_month = dict(
            zip(last_year["report_period"].dt.month, last_year["passengers"].astype(float))
        )
        self._fallback = float(last_year["passengers"].mean())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        months = frame["report_period"].dt.month
        return np.array([self._by_month.get(m, self._fallback) for m in months], dtype=float)


def seasonal_index(monthly: pd.DataFrame) -> pd.Series:
    """Month-of-year multipliers (mean 1.0) estimated outside the COVID period.

    Each month is divided by a centered 12-month average, and the median ratio per
    calendar month is kept. Ratios from SHOCK_START to SHOCK_END are ignored because
    the collapse and recovery, not the calendar, drove those months. If that leaves a
    calendar month without any ratio, all ratios are used; a month that still has none
    gets a neutral 1.0.
    """
    series = monthly.set_index("report_period")["passengers"].astype(float)
    level = series.rolling(12, center=True).mean()
    ratio = (series / level).replace([np.inf, -np.inf], np.nan).dropna()
    normal = ratio[(ratio.index < SHOCK_START) | (ratio.index > SHOCK_END)]
    index = normal.groupby(normal.index.month).median()
    if len(index) < 12:
        index = ratio.groupby(ratio.index.month).median()
    index = index.reindex(range(1, 13)).fillna(1.0)
    mean = index.mean()
    return index / mean if mean > 0 else index.fillna(1.0)


@dataclass
class LevelSeasonalModel:
    """Current model: recent deseasonalized level times the month-of-year index."""

    level_months: int = LEVEL_MONTHS
    name: str = field(default="level_seasonal", init=False)

    def fit(self, monthly: pd.DataFrame) -> "LevelSeasonalModel":
        self.index_ = seasonal_index(monthly)
        recent = monthly.tail(self.level_months)
        multipliers = recent["report_period"].dt.month.map(self.index_).to_numpy()
        deseasonalized = recent["passengers"].to_numpy(dtype=float) / np.where(
            multipliers > 0, multipliers, 1.0
        )
        self.level_ = float(deseasonalized.mean())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        multipliers = frame["report_period"].dt.month.map(self.index_).to_numpy(dtype=float)
        return np.maximum(0, self.level_ * multipliers)


def make_model(name: str):
    if name == "trend":
        return TrendModel()
    if name == "seasonal_naive":
        return SeasonalNaiveModel()
    if name == "level_seasonal":
        return LevelSeasonalModel()
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODEL_NAMES)}")


# ----------------------------------------------------------------------- evaluation


def _metrics(actual: pd.Series, predicted: np.ndarray, test_months: int) -> dict:
    actual = actual.to_numpy(dtype=float)
    nonzero = actual > 0
    mape = (
        float(np.mean(np.abs(actual[nonzero] - predicted[nonzero]) / actual[nonzero]) * 100)
        if nonzero.any()
        else float("nan")
    )
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "mape": mape,
        "r2": float(r2_score(actual, predicted)),
        "test_months": test_months,
    }


def _split(monthly: pd.DataFrame, test_months: int):
    if len(monthly) <= test_months + 12:
        raise ValueError("At least 25 months are required for a 12-month backtest.")
    split = len(monthly) - test_months
    return monthly.iloc[:split], monthly.iloc[split:]


def compare_models(monthly: pd.DataFrame, test_months: int = 12) -> dict:
    """Score every model on the latest months, which none of them sees in training."""
    train, test = _split(monthly, test_months)
    return {
        name: _metrics(test["passengers"], make_model(name).fit(train).predict(test), test_months)
        for name in MODEL_NAMES
    }


def holdout_predictions(monthly: pd.DataFrame, test_months: int = 12) -> pd.DataFrame:
    """Actual and predicted passengers for the holdout months, one column per model."""
    train, test = _split(monthly, test_months)
    out = test[["report_period", "passengers"]].rename(columns={"passengers": "actual"}).copy()
    for name in MODEL_NAMES:
        out[name] = make_model(name).fit(train).predict(test)
    return out.reset_index(drop=True)


def rolling_backtest(monthly: pd.DataFrame, horizon: int = 12, first_year: int = 2012) -> pd.DataFrame:
    """Repeat the 12-month test from many starting points.

    For each year, train on everything through October and predict the following
    ``horizon`` months. Returns one row per origin year and model.
    """
    rows = []
    last = monthly["report_period"].max()
    for year in range(first_year, last.year + 1):
        origin = pd.Timestamp(year=year, month=10, day=1)
        matches = monthly.index[monthly["report_period"] == origin]
        if len(matches) == 0:
            continue
        cut = monthly.index.get_loc(matches[0]) + 1
        train, test = monthly.iloc[:cut], monthly.iloc[cut : cut + horizon]
        if len(train) < 36 or len(test) < horizon:
            continue
        for name in MODEL_NAMES:
            scores = _metrics(test["passengers"], make_model(name).fit(train).predict(test), horizon)
            rows.append({"origin": f"{year}-10", "model": name, "mae": scores["mae"], "mape": scores["mape"]})
    return pd.DataFrame(rows)


def evaluate_and_fit(monthly: pd.DataFrame, test_months: int = 12, model: str = "level_seasonal"):
    """Backtest the chosen model on the latest months, then refit it on all data."""
    train, test = _split(monthly, test_months)
    metrics = _metrics(test["passengers"], make_model(model).fit(train).predict(test), test_months)
    return make_model(model).fit(monthly), metrics


def forecast(model, monthly: pd.DataFrame, months: int) -> pd.DataFrame:
    """Forecast the requested number of months after the final observation."""
    future = _future_frame(monthly, months)
    future["passengers"] = np.maximum(0, model.predict(future)).round().astype(int)
    return future


# --------------------------------------------------------------------------- charts


def save_chart(monthly: pd.DataFrame, future: pd.DataFrame, terminal: str, output: Path) -> None:
    """Save an accessible historical-and-forecast chart."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(monthly["report_period"], monthly["passengers"], color="#2563eb", label="Historical")
    bridge_dates = pd.concat([monthly["report_period"].tail(1), future["report_period"]])
    bridge_values = pd.concat([monthly["passengers"].tail(1), future["passengers"]])
    ax.plot(bridge_dates, bridge_values, "o--", color="#f97316", label="Model estimate")
    ax.axvline(monthly["report_period"].max(), color="#64748b", linestyle=":")
    ax.set(title=f"LAX {terminal}: monthly passenger traffic", xlabel="Month", ylabel="Passengers")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def save_holdout_chart(monthly: pd.DataFrame, terminal: str, output: Path, test_months: int = 12) -> None:
    """Chart the holdout months: actual traffic against the first and current models."""
    output.parent.mkdir(parents=True, exist_ok=True)
    held = holdout_predictions(monthly, test_months)
    context = monthly.iloc[-(test_months + 36) : -test_months + 1]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(context["report_period"], context["passengers"], color="#94a3b8", label="Training data")
    ax.plot(held["report_period"], held["actual"], color="#0f172a", linewidth=2.4, label="Actual (held out)")
    ax.plot(held["report_period"], held["trend"], "o--", color="#dc2626", label="First model: single trend")
    ax.plot(held["report_period"], held["level_seasonal"], "o-", color="#0f766e", label="Current model: recent level x season")
    ax.set(
        title=f"LAX {terminal}: last {test_months} months, predicted without seeing them",
        xlabel="Month",
        ylabel="Passengers",
    )
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------------ CLI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze and forecast monthly passenger traffic at LAX terminals.")
    parser.add_argument("--terminal", default="T1", help="Terminal label, such as T1 or TBIT")
    parser.add_argument("--months", type=int, default=12, help="Forecast horizon (1-24)")
    parser.add_argument("--model", default="level_seasonal", choices=MODEL_NAMES)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--list-terminals", action="store_true")
    parser.add_argument("--backtest", action="store_true", help="Also run the rolling yearly backtest")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    traffic = load_traffic(args.database)
    if args.list_terminals:
        print("\n".join(sorted(traffic["terminal"].unique())))
        return
    if not 1 <= args.months <= 24:
        raise SystemExit("--months must be between 1 and 24")
    monthly = monthly_traffic(traffic, args.terminal)
    model, metrics = evaluate_and_fit(monthly, model=args.model)
    comparison = compare_models(monthly)
    future = forecast(model, monthly, args.months)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    future.to_csv(args.output_dir / "forecast.csv", index=False)
    report = {"terminal": args.terminal, "model": args.model, "holdout": metrics, "model_comparison": comparison}
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    save_chart(monthly, future, args.terminal, args.output_dir / "forecast.png")
    save_holdout_chart(monthly, args.terminal, args.output_dir / "holdout_comparison.png")
    print(json.dumps(report, indent=2))
    if args.backtest:
        backtest = rolling_backtest(monthly)
        backtest.to_csv(args.output_dir / "rolling_backtest.csv", index=False)
        print(backtest.pivot(index="origin", columns="model", values="mape").round(1).to_string())
    print(future.to_string(index=False))


if __name__ == "__main__":
    main()
