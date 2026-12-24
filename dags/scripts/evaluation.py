import pandas as pd

from scripts.features import REGRESSORS
from scripts.forecaster_training.prophet_trainer import train_model


def backtest(data: pd.DataFrame, weeks: int = 52) -> pd.DataFrame:
    """Forecasts each of the last `weeks` weeks with a model trained only on what was known at the time.

    The week before the target is left out of the training because it is still running when the forecast is made.
    Compares the model with two simple rules: repeating the last complete week and the same week of last year.
    The temperature is the observed one, so the error of the weather forecast is not included.
    """
    rows = []
    for position in range(len(data) - weeks, len(data)):
        target = data.iloc[[position]]
        known = data[data["ds"] <= target["ds"].iloc[0] - pd.Timedelta(weeks=2)]
        forecast = train_model(known).predict(target[["ds", *REGRESSORS]]).iloc[0]
        rows.append({
            "ds": target["ds"].iloc[0],
            "y": target["y"].iloc[0],
            "model": forecast["yhat"],
            "lower": forecast["yhat_lower"],
            "upper": forecast["yhat_upper"],
            "last_complete_week": target["load_two_weeks_before"].iloc[0],
        })
    result = pd.DataFrame(rows)
    load = data.set_index("ds")["y"]
    result["same_week_last_year"] = (result["ds"] - pd.Timedelta(weeks=52)).map(load)
    return result


def mape(result: pd.DataFrame, column: str) -> float:
    """Mean absolute percentage error, in percent."""
    return float(((result[column] - result["y"]).abs() / result["y"]).mean() * 100)
