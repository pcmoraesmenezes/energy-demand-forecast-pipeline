from datetime import date

import pandas as pd
import pytest

from core.basic_configs import WEATHER_LOCATIONS
from scripts.features import add_calendar_flags, add_recent_load, next_week_start, week_start, weekly_temperature


@pytest.mark.parametrize("year", range(2016, 2028))
def test_week_start_follows_the_iso_calendar(year):
    result = week_start(pd.Series([year, year]), pd.Series([1, 52]))
    assert [day.date() for day in result] == [date.fromisocalendar(year, 1, 1), date.fromisocalendar(year, 52, 1)]


@pytest.mark.parametrize("today, expected", [
    ("2026-12-21", "2026-12-28"),
    ("2026-12-24 13:30", "2026-12-28"),
    ("2026-12-27", "2026-12-28"),
])
def test_next_week_is_never_the_current_one(today, expected):
    assert next_week_start(pd.Timestamp(today)) == pd.Timestamp(expected)


def test_temperature_belongs_to_its_own_week():
    days = pd.date_range("2025-06-02", periods=14)
    daily = pd.DataFrame({place["name"]: [10.0] * 7 + [30.0] * 7 for place in WEATHER_LOCATIONS}, index=days)
    weekly = weekly_temperature(daily)
    assert weekly["ds"].tolist() == [pd.Timestamp("2025-06-02"), pd.Timestamp("2025-06-09")]
    assert weekly["temp_max_br"].tolist() == pytest.approx([10.0, 30.0])


def test_recent_load_never_comes_from_the_week_before():
    history = pd.DataFrame({"ds": pd.date_range("2026-01-05", periods=4, freq="W-MON"), "y": [1.0, 2.0, 3.0, 4.0]})
    assert add_recent_load(history, history)["load_two_weeks_before"].tolist()[2:] == [1.0, 2.0]


def test_calendar_flags():
    weeks = pd.DataFrame({"ds": pd.to_datetime(["2020-12-21", "2026-08-03"])})
    flags = add_calendar_flags(weeks)
    assert flags["is_holiday_week"].tolist() == [1, 0]
    assert flags["is_pandemic_period"].tolist() == [1, 0]
