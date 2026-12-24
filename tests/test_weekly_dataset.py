import pandas as pd

from scripts.data_handler.pre_process_data import merge_new_weeks, to_weekly_load


def hourly(start, end, load=1.0):
    return pd.DataFrame({"din_instante": pd.date_range(start, end, freq="h"), "val_cargaenergiahomwmed": load})


def test_running_week_is_left_out():
    weekly = to_weekly_load(hourly("2026-06-01 00:00", "2026-06-10 12:00"))
    assert weekly[["year", "week"]].values.tolist() == [[2026, 23]]
    assert weekly["val_cargaenergiahomwmed"].tolist() == [168.0]


def test_week_of_new_year_is_complete_when_both_files_are_joined():
    two_files = pd.concat([hourly("2025-12-29 00:00", "2025-12-31 23:00"), hourly("2026-01-01 00:00", "2026-01-04 23:00")])
    assert to_weekly_load(two_files)[["year", "week"]].values.tolist() == [[2026, 1]]


def test_subsystems_of_the_same_hour_are_added():
    both = pd.concat([hourly("2026-06-01 00:00", "2026-06-07 23:00", 2.0), hourly("2026-06-01 00:00", "2026-06-07 23:00", 3.0)])
    assert to_weekly_load(both)["val_cargaenergiahomwmed"].tolist() == [840.0]


def test_revised_week_replaces_the_old_value():
    old = pd.DataFrame({"year": [2026, 2026], "week": [1, 2], "val_cargaenergiahomwmed": [10.0, 20.0]})
    new = pd.DataFrame({"year": [2026, 2026], "week": [2, 3], "val_cargaenergiahomwmed": [21.0, 30.0]})
    assert merge_new_weeks(old, new)["val_cargaenergiahomwmed"].tolist() == [10.0, 21.0, 30.0]
