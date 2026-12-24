import os

import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json

from scripts.features import REGRESSORS


def train_model(training_data: pd.DataFrame) -> Prophet:
    model = Prophet(weekly_seasonality=False, daily_seasonality=False)
    for regressor in REGRESSORS:
        model.add_regressor(regressor)
    return model.fit(training_data)


def save_model(model: Prophet, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as file:
        file.write(model_to_json(model))
