import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry

from core.basic_configs import WEATHER_LOCATIONS


def daily_max_temperature(api_url: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Daily maximum temperature from Open-Meteo, one column per location, indexed by date."""
    session = retry(requests_cache.CachedSession(".cache", expire_after=3600), retries=5, backoff_factor=0.2)
    responses = openmeteo_requests.Client(session=session).weather_api(api_url, params={
        "latitude": [location["lat"] for location in WEATHER_LOCATIONS],
        "longitude": [location["long"] for location in WEATHER_LOCATIONS],
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "daily": "temperature_2m_max",
        "timezone": "America/Sao_Paulo",
    })
    dates = pd.date_range(start.normalize(), end.normalize(), freq="D")
    return pd.DataFrame(
        {
            location["name"]: pd.Series(response.Daily().Variables(0).ValuesAsNumpy()[:len(dates)])
            for location, response in zip(WEATHER_LOCATIONS, responses)
        }
    ).set_axis(dates)
