from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lax_traffic_analysis import (
    MODEL_NAMES,
    compare_models,
    evaluate_and_fit,
    forecast,
    load_traffic,
    monthly_traffic,
    rolling_backtest,
    seasonal_index,
)


@pytest.fixture(scope="module")
def traffic():
    return load_traffic()


@pytest.fixture(scope="module")
def t1(traffic):
    return monthly_traffic(traffic, "T1")


def test_database_loads_expected_shape(traffic):
    # The database contains repeated source rows; the loader returns the
    # deduplicated analytical grain used by the model.
    assert len(traffic) > 7_000
    assert {"terminal", "report_period", "passenger_count"} == set(traffic.columns)
    assert traffic["passenger_count"].ge(0).all()


def test_forecast_is_monthly_and_nonnegative(t1):
    model, metrics = evaluate_and_fit(t1)
    future = forecast(model, t1, 6)
    assert len(future) == 6
    assert future["passengers"].ge(0).all()
    assert future["report_period"].iloc[0] > t1["report_period"].max()
    assert pd.infer_freq(future["report_period"]) == "MS"
    assert set(metrics) == {"mae", "rmse", "mape", "r2", "test_months"}


def test_terminal_matching_is_case_insensitive(traffic):
    assert len(monthly_traffic(traffic, "tbit")) == len(monthly_traffic(traffic, "TBIT"))


def test_seasonal_index_is_normalized(t1):
    index = seasonal_index(t1)
    assert list(index.index) == list(range(1, 13))
    assert index.mean() == pytest.approx(1.0)
    assert index.gt(0).all()


def test_current_model_beats_first_attempt_on_holdout(t1):
    scores = compare_models(t1)
    assert set(scores) == set(MODEL_NAMES)
    assert scores["level_seasonal"]["mae"] < scores["trend"]["mae"]
    assert scores["level_seasonal"]["mae"] < scores["seasonal_naive"]["mae"]


def test_every_model_forecasts_every_terminal(traffic):
    for terminal in sorted(traffic["terminal"].unique()):
        monthly = monthly_traffic(traffic, terminal)
        if len(monthly) <= 24:
            continue
        for name in MODEL_NAMES:
            model, _ = evaluate_and_fit(monthly, model=name)
            assert forecast(model, monthly, 12)["passengers"].ge(0).all()


def test_rolling_backtest_covers_each_model(t1):
    backtest = rolling_backtest(t1)
    assert set(backtest["model"]) == set(MODEL_NAMES)
    assert backtest.groupby("origin").size().eq(len(MODEL_NAMES)).all()
