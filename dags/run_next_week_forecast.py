import os

import pendulum
from airflow.sdk import Param, dag, task

from core.basic_configs import (
    DATASET_PATH, FORECAST_PATH, MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI, MODEL_DIR, MODEL_NAME,
)


@dag(
    dag_id="next_week_forecast",
    description="Forecasts the load of the coming week with the last trained model",
    start_date=pendulum.datetime(2025, 1, 1, tz="America/Sao_Paulo"),
    schedule=None,
    catchup=False,
    tags=["energy", "forecast"],
    params={
        "reference_date": Param(None, type=["string", "null"], description="YYYY-MM-DD. Uses today when empty"),
        "model_path": Param(os.path.join(MODEL_DIR, f"{MODEL_NAME}.json"), type="string"),
    },
)
def energy_forecast_pipeline():
    @task
    def forecast(params=None):
        import mlflow
        import pandas as pd

        from scripts.forecasting.run_forecast import run_forecast

        result = run_forecast(params["model_path"], pd.read_csv(DATASET_PATH), params["reference_date"])
        os.makedirs(os.path.dirname(FORECAST_PATH), exist_ok=True)
        result.to_csv(FORECAST_PATH, index=False)

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=f"forecast_{result['ds'].iloc[0].date()}"):
            mlflow.log_param("model_path", params["model_path"])
            mlflow.log_artifact(FORECAST_PATH)

    forecast()


energy_forecast_pipeline()
