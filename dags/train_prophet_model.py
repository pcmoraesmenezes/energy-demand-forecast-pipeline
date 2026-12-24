import os

import pendulum
from airflow.sdk import Param, dag, task

from core.basic_configs import DATASET_PATH, MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI, MODEL_DIR, MODEL_NAME


@dag(
    dag_id="train_energy_demand_prophet",
    description="Measures the model on the last weeks, trains it on all the data and registers it in MLflow",
    start_date=pendulum.datetime(2025, 1, 1, tz="America/Sao_Paulo"),
    schedule=None,
    catchup=False,
    tags=["energy", "training"],
    params={
        "model_name": Param(MODEL_NAME, type="string", description="Name in the MLflow registry"),
        "backtest_weeks": Param(52, type="integer", minimum=1),
    },
)
def energy_training_pipeline():
    @task
    def train(params=None):
        import mlflow
        import pandas as pd
        from mlflow.models import infer_signature

        from scripts.evaluation import backtest, mape
        from scripts.features import REGRESSORS
        from scripts.forecaster_training.feature_engineering import build_training_data
        from scripts.forecaster_training.prophet_trainer import save_model, train_model

        data = build_training_data(pd.read_csv(DATASET_PATH))
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

        with mlflow.start_run(run_name=f"train_{params['model_name']}"):
            mlflow.set_tag("model_type", "Prophet")
            mlflow.log_params({"weeks": len(data), "last_week": data["ds"].max().date(), "regressors": REGRESSORS})

            result = backtest(data, params["backtest_weeks"])
            mlflow.log_metrics({
                "backtest_mape": mape(result, "model"),
                "backtest_mae": (result["model"] - result["y"]).abs().mean(),
                "backtest_interval_coverage": result["y"].between(result["lower"], result["upper"]).mean(),
                "rule_last_complete_week_mape": mape(result, "last_complete_week"),
                "rule_same_week_last_year_mape": mape(result, "same_week_last_year"),
            })

            model = train_model(data)
            sample = data[["ds", *REGRESSORS]].head()
            mlflow.prophet.log_model(
                model,
                name="model",
                registered_model_name=params["model_name"],
                signature=infer_signature(sample, model.predict(sample)),
                input_example=sample,
            )
            save_model(model, os.path.join(MODEL_DIR, f"{params['model_name']}.json"))

    train()


energy_training_pipeline()
