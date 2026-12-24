import pendulum
from airflow.sdk import Param, dag, task

from core.basic_configs import DATASET_PATH


@dag(
    dag_id="update_energy_data_weekly",
    description="Downloads the hourly load from ONS and updates the weekly dataset",
    schedule="0 8 * * 1",
    start_date=pendulum.datetime(2025, 1, 1, tz="America/Sao_Paulo"),
    catchup=False,
    default_args={"retries": 1},
    tags=["energy", "etl"],
    params={
        "first_year": Param(None, type=["integer", "null"], description="Set to 2016 on the first run to load the history"),
    },
)
def energy_update_pipeline():
    @task
    def update(params=None):
        from scripts.data_handler.pre_process_data import update_dataset

        current_year = pendulum.now("America/Sao_Paulo").year
        first_year = params["first_year"] or current_year - 1
        update_dataset(list(range(first_year, current_year + 1)), DATASET_PATH)

    update()


energy_update_pipeline()
