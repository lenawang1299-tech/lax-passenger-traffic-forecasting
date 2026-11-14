from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lax_traffic_analysis import evaluate_and_fit, forecast, load_traffic, monthly_traffic


def test_database_loads_expected_shape():
    data = load_traffic()
    # The database contains repeated source rows; the loader returns the
    # deduplicated analytical grain used by the model.
    assert len(data) > 7_000
    assert {"terminal", "report_period", "passenger_count"} == set(data.columns)
    assert data["passenger_count"].ge(0).all()


def test_forecast_is_monthly_and_nonnegative():
    monthly = monthly_traffic(load_traffic(), "T1")
    model, metrics = evaluate_and_fit(monthly)
    future = forecast(model, monthly, 6)
    assert len(future) == 6
    assert future["passengers"].ge(0).all()
    assert future["report_period"].iloc[0] > monthly["report_period"].max()
    assert pd.infer_freq(future["report_period"]) == "MS"
    assert set(metrics) == {"mae", "rmse", "r2", "test_months"}


def test_terminal_matching_is_case_insensitive():
    data = load_traffic()
    assert len(monthly_traffic(data, "tbit")) == len(monthly_traffic(data, "TBIT"))
