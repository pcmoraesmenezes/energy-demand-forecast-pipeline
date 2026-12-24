from typing import Optional

import pandas as pd
from prophet.serialize import model_from_json

from core.basic_configs import WEATHER_FORECAST_API
from scripts.features import (
    REGRESSORS, add_calendar_flags, add_recent_load, next_week_start, to_prophet_format, weekly_temperature,
)
from scripts.weather import daily_max_temperature


def build_next_week(dataset: pd.DataFrame, reference_date: Optional[str] = None) -> pd.DataFrame:
    """The coming week with its regressors, using the weather forecast."""
    monday = next_week_start(pd.Timestamp(reference_date) if reference_date else pd.Timestamp.today())
    daily = daily_max_temperature(WEATHER_FORECAST_API, monday, monday + pd.Timedelta(days=6))

    week = add_calendar_flags(pd.DataFrame({"ds": [monday]})).merge(weekly_temperature(daily), on="ds")
    week = add_recent_load(week, history=to_prophet_format(dataset))
    missing = week[REGRESSORS].columns[week[REGRESSORS].isna().any()].tolist()
    if missing:
        raise ValueError(f"No data for {missing} in the week of {monday.date()}. Update the dataset first.")
    return week


def run_forecast(model_path: str, dataset: pd.DataFrame, reference_date: Optional[str] = None) -> pd.DataFrame:
    with open(model_path) as file:
        model = model_from_json(file.read())
    return model.predict(build_next_week(dataset, reference_date))
