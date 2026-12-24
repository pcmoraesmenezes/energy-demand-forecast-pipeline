import io
import logging

import pandas as pd
import requests

from core.basic_configs import ONS_LOAD_URL

logger = logging.getLogger(__name__)


def download_energy_data(year: int) -> pd.DataFrame:
    """Hourly load of a year, by subsystem, from the ONS open data portal."""
    url = ONS_LOAD_URL.format(year=year)
    logger.info("Downloading %s", url)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.content.decode("utf-8")), sep=";", parse_dates=["din_instante"])
