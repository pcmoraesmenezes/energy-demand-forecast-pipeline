import logging
import os

import pandas as pd

from scripts.data_handler.energy_downloader import download_energy_data

logger = logging.getLogger(__name__)

HOURS_IN_WEEK = 168
COLUMNS = ["year", "week", "val_cargaenergiahomwmed"]


def to_weekly_load(hourly: pd.DataFrame) -> pd.DataFrame:
    """Sums the hourly load by ISO week and drops the weeks that are not complete."""
    iso = hourly["din_instante"].dt.isocalendar()
    weekly = (
        hourly.assign(year=iso.year.astype(int), week=iso.week.astype(int))
        .groupby(["year", "week"], as_index=False)
        .agg(hours=("din_instante", "nunique"), val_cargaenergiahomwmed=("val_cargaenergiahomwmed", "sum"))
    )
    return weekly.loc[weekly["hours"] == HOURS_IN_WEEK, COLUMNS].reset_index(drop=True)


def merge_new_weeks(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Adds new weeks and replaces the ones ONS has revised."""
    if existing.empty:
        return new.reset_index(drop=True)
    merged = pd.concat([existing[COLUMNS], new[COLUMNS]])
    return merged.drop_duplicates(["year", "week"], keep="last").sort_values(["year", "week"]).reset_index(drop=True)


def update_dataset(years: list[int], file_path: str) -> pd.DataFrame:
    """Downloads the given years and updates the weekly dataset on disk."""
    # Years are joined before the weekly sum because the week of New Year is split between two files.
    hourly = pd.concat([download_energy_data(year) for year in years])
    existing = pd.read_csv(file_path) if os.path.exists(file_path) else pd.DataFrame(columns=COLUMNS)

    dataset = merge_new_weeks(existing, to_weekly_load(hourly))
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    dataset.to_csv(file_path, index=False)
    logger.info("Dataset has %d weeks, %d before the update", len(dataset), len(existing))
    return dataset
