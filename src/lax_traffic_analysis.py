"""Analyze and forecast monthly passenger traffic at LAX terminals."""

from __future__ import annotations

import argparse
import json
import sqlite3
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


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    month = frame["report_period"].dt.month
    return pd.DataFrame(
        {
            "trend": frame["time_index"],
            "month_sin": np.sin(2 * np.pi * month / 12),
            "month_cos": np.cos(2 * np.pi * month / 12),
        },
        index=frame.index,
    )


def evaluate_and_fit(monthly: pd.DataFrame, test_months: int = 12):
    """Backtest on the latest months, then fit a log-linear seasonal model."""
    if len(monthly) <= test_months + 12:
        raise ValueError("At least 25 months are required for a 12-month backtest.")
    split = len(monthly) - test_months
    train, test = monthly.iloc[:split], monthly.iloc[split:]
    model = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), LinearRegression()),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    model.fit(_features(train), train["passengers"])
    predicted = np.maximum(0, model.predict(_features(test)))
    metrics = {
        "mae": float(mean_absolute_error(test["passengers"], predicted)),
        "rmse": float(mean_squared_error(test["passengers"], predicted) ** 0.5),
        "r2": float(r2_score(test["passengers"], predicted)),
        "test_months": test_months,
    }
    model.fit(_features(monthly), monthly["passengers"])
    return model, metrics


def forecast(model, monthly: pd.DataFrame, months: int) -> pd.DataFrame:
    """Forecast the requested number of months after the final observation."""
    dates = pd.date_range(monthly["report_period"].max() + pd.offsets.MonthBegin(), periods=months, freq="MS")
    future = pd.DataFrame(
        {"report_period": dates, "time_index": np.arange(len(monthly), len(monthly) + months)}
    )
    future["passengers"] = np.maximum(0, model.predict(_features(future))).round().astype(int)
    return future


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
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal", default="T1", help="Terminal label, such as T1 or TBIT")
    parser.add_argument("--months", type=int, default=12, help="Forecast horizon (1-24)")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--list-terminals", action="store_true")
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
    model, metrics = evaluate_and_fit(monthly)
    future = forecast(model, monthly, args.months)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    future.to_csv(args.output_dir / "forecast.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    save_chart(monthly, future, args.terminal, args.output_dir / "forecast.png")
    print(json.dumps(metrics, indent=2))
    print(future.to_string(index=False))


if __name__ == "__main__":
    main()
