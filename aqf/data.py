"""Loading the Kaggle 'Air Quality Data in India' files (version 12)."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "raw"


def load_city_day(cities=None):
    df = pd.read_csv(DATA / "city_day.csv", parse_dates=["Date"])
    if cities is not None:
        df = df[df.City.isin(cities)]
    return df
