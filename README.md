# energy-demand-forecast-pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/header-dark.png">
  <img src="docs/images/header-light.png" alt="Actual weekly load and forecast over 52 weeks. The model has a mean error of 2.24%, against 2.80% for repeating the last complete week" width="846">
</picture>

Forecasts how much electricity Brazil will use next week. Airflow downloads the hourly load published by the grid operator (ONS) and the weather, Prophet makes the forecast, MLflow keeps every training run, and a Streamlit dashboard shows the result.

## Is the model worth it?

It has to beat a rule anyone could follow: next week will be like the last complete one. Mean absolute percentage error over 52 weeks, December 2025 to December 2026:

| | Error |
|---|---|
| **Model** | **2.24%** |
| Same model, without the recent load | 2.51% |
| Repeating the last complete week | 2.80% |
| Repeating the same week of last year | 4.76% |

Each week was forecast by a model trained only on what was known at the time. When you forecast next week, the current one is still running, so the most recent load the model can use is from two weeks before the target. The version with the recent load was chosen on the 52 weeks before these, where it also did better (1.92% against 2.22%).

Two caveats. The test uses the temperature that was observed, so the error of a real weather forecast comes on top. And the 80% interval is too narrow: it contained the actual load in only about half of the weeks.

![Dashboard with the forecast of the coming week, the error of the model and the load of the last year](docs/images/dashboard.png)

## How it works

```mermaid
flowchart LR
    ONS[Hourly load<br/>ONS] --> U[update_energy_data_weekly]
    U --> D[(Weekly dataset)]
    D --> T[train_energy_demand_prophet]
    W[Weather<br/>Open-Meteo] --> T
    T --> M[MLflow]
    T --> F[next_week_forecast]
    W --> F
    D --> F
    F --> S[Streamlit dashboard]
    M --> S
```

| Workflow | What it does |
|---|---|
| `update_energy_data_weekly` | Every Monday, adds the weeks that are complete and replaces the ones ONS has revised |
| `train_energy_demand_prophet` | Measures the model on the last 52 weeks, trains it on everything and registers it in MLflow |
| `next_week_forecast` | Forecasts the coming week with the last trained model |

The model uses the yearly seasonality and trend of Prophet, plus four variables: holidays in the week, the pandemic period, the average maximum temperature of eight cities weighted by regional load, and the load of two weeks before. Training and forecasting build them with the same functions, in `dags/scripts/features.py`.

## Running it

You need Docker with about 4 GB of memory.

```bash
git clone https://github.com/pcmoraesmenezes/energy-demand-forecast-pipeline
cd energy-demand-forecast-pipeline
echo "AIRFLOW_UID=$(id -u)" > .env
docker compose up -d --build
```

| Service | Address |
|---|---|
| Airflow | http://localhost:8080 (`airflow` / `airflow`) |
| MLflow | http://localhost:5000 |
| Dashboard | http://localhost:8501 |

In Airflow, turn the three workflows on and trigger them in this order:

1. `update_energy_data_weekly`, with `first_year` set to 2016 to load the history
2. `train_energy_demand_prophet`
3. `next_week_forecast`

## Tests

```bash
uv run --no-project --python 3.12 --with-requirements requirements-test.txt pytest
```

They cover the mistakes that are easy to make with weekly data: weeks that belong to another year, weeks still running, temperature paired with the wrong week, and using a load that would not be known yet.

## Where things are

| Folder | Content |
|---|---|
| `dags/` | The three workflows |
| `dags/scripts/` | Download, features, training, evaluation and forecast |
| `streamlit_app/` | The dashboard |
| `notebooks/` | First exploration of the data |
| `tests/` | Tests of the dataset and of the features |

Data: [ONS open data](https://dados.ons.org.br/) and [Open-Meteo](https://open-meteo.com/).
