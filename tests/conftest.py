import sys
from pathlib import Path

# Airflow puts the dags folder on the path.
sys.path.insert(0, str(Path(__file__).parent.parent / "dags"))
