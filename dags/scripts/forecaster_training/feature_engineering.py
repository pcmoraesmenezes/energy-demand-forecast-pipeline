import pandas as pd

from core.basic_configs import WEATHER_ARCHIVE_API
from scripts.features import add_calendar_flags, add_recent_load, to_prophet_format, weekly_temperature
from scripts.weather import daily_max_temperature


def build_training_data(dataset: pd.DataFrame) -> pd.DataFrame:
    """Weekly dataset in the Prophet format (`ds`, `y`) with the regressors."""
    df = to_prophet_format(dataset)
    df = add_recent_load(add_calendar_flags(df), history=df)

    daily = daily_max_temperature(WEATHER_ARCHIVE_API, df["ds"].min(), df["ds"].max() + pd.Timedelta(days=6))
    # The first weeks have no earlier load, and the weather archive is a few days behind on the last one.
    return df.merge(weekly_temperature(daily), on="ds", how="left").dropna().reset_index(drop=True)
