"""Features shared by training and forecasting, so both see the same definition of a week."""
import holidays
import pandas as pd

from core.basic_configs import PANDEMIC_END_DATE, PANDEMIC_START_DATE, WEATHER_LOCATIONS

REGRESSORS = ["is_holiday_week", "is_pandemic_period", "temp_max_br", "load_two_weeks_before"]
_HOLIDAYS = holidays.BR(categories={"public", "optional"}) + holidays.BR(subdiv="SP")


def week_start(year: pd.Series, week: pd.Series) -> pd.Series:
    """Monday of each ISO week."""
    iso = year.astype(str) + "-" + week.astype(str).str.zfill(2) + "-1"
    return pd.to_datetime(iso, format="%G-%V-%u")


def next_week_start(reference: pd.Timestamp) -> pd.Timestamp:
    """The Monday after the reference date, a week ahead when it is already a Monday."""
    return reference.normalize() + pd.Timedelta(days=7 - reference.weekday())


def add_calendar_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the holiday and pandemic flags to weeks identified by their Monday in `ds`."""
    df = df.copy()
    df["is_holiday_week"] = df["ds"].map(
        lambda monday: int(any(monday + pd.Timedelta(days=day) in _HOLIDAYS for day in range(7)))
    )
    df["is_pandemic_period"] = df["ds"].between(PANDEMIC_START_DATE, PANDEMIC_END_DATE).astype(int)
    return df


def add_recent_load(df: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Adds the load of two weeks before each week. `history` has one row per week, in `ds` and `y`.

    The week right before the target is still running when the forecast is made, so its load is unknown.
    """
    load = history.set_index("ds")["y"]
    return df.assign(load_two_weeks_before=(df["ds"] - pd.Timedelta(weeks=2)).map(load))


def to_prophet_format(dataset: pd.DataFrame) -> pd.DataFrame:
    """Weekly dataset as `ds` (Monday) and `y` (load), sorted by date."""
    return pd.DataFrame({
        "ds": week_start(dataset["year"], dataset["week"]),
        "y": dataset["val_cargaenergiahomwmed"],
    }).sort_values("ds").reset_index(drop=True)


def weekly_temperature(daily: pd.DataFrame) -> pd.DataFrame:
    """Averages daily temperatures (one column per location, indexed by date) into one weighted value per week."""
    weights = {location["name"]: location["weight"] for location in WEATHER_LOCATIONS}
    national = daily[list(weights)].mul(pd.Series(weights)).sum(axis=1, skipna=False)
    weekly = national.resample("W-MON", closed="left", label="left").mean()
    return weekly.rename("temp_max_br").rename_axis("ds").reset_index()
