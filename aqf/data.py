"""Loading the Kaggle 'Air Quality Data in India' files (version 12).

What I checked about the files (see notebooks/01_explore.ipynb):
- city_hour PM2.5 = mean of the stations that reported in that hour
- city_day PM2.5  = mean of city_hour over 00:00..23:00 of the date (local clock)
- PM2.5 is in ug/m3 (CPCB), timestamps look like IST (diurnal min mid afternoon)
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "raw"

MIN_HOURS = 18  # a day mean from fewer hours than this is not used as a target / input

SEASONS = {12: "winter", 1: "winter", 2: "winter",
           3: "summer", 4: "summer", 5: "summer",
           6: "monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon",
           10: "post_monsoon", 11: "post_monsoon"}

LOCKDOWN_START = pd.Timestamp("2020-03-25")


def load_city_day(cities=None):
    df = pd.read_csv(DATA / "city_day.csv", parse_dates=["Date"])
    if cities is not None:
        df = df[df.City.isin(cities)]
    return df


def hours_per_day(cities):
    """number of hours with a PM2.5 value, per city and date"""
    h = pd.read_csv(DATA / "city_hour.csv", usecols=["City", "Datetime", "PM2.5"],
                    parse_dates=["Datetime"])
    h = h[h.City.isin(cities)]
    h["Date"] = h.Datetime.dt.normalize()
    return h.groupby(["City", "Date"])["PM2.5"].count().rename("n_hours")


def stations_per_day(cities):
    st = pd.read_csv(DATA / "stations.csv", encoding="utf-8-sig")
    sd = pd.read_csv(DATA / "station_day.csv", usecols=["StationId", "Date", "PM2.5"],
                     parse_dates=["Date"])
    sd = sd.merge(st[["StationId", "City"]], on="StationId")
    sd = sd[sd.City.isin(cities) & sd["PM2.5"].notna()]
    return sd.groupby(["City", "Date"]).StationId.nunique().rename("n_stations")


def daily_panel(cities):
    """One row per city and calendar day (no gaps in the index).

    pm25 is the city-day value, set to NaN when fewer than MIN_HOURS hours were
    reported. pm25_raw keeps the original value.
    """
    cd = load_city_day(cities)[["City", "Date", "PM2.5", "AQI"]]
    cd = cd.rename(columns={"PM2.5": "pm25_raw", "AQI": "aqi"})
    full = []
    for c in cities:
        d = cd[cd.City == c].set_index("Date")
        idx = pd.date_range(d.index.min(), d.index.max(), freq="D")
        d = d.reindex(idx)
        d["City"] = c
        d.index.name = "Date"
        full.append(d.reset_index())
    p = pd.concat(full, ignore_index=True)
    p = p.merge(hours_per_day(cities).reset_index(), on=["City", "Date"], how="left")
    p = p.merge(stations_per_day(cities).reset_index(), on=["City", "Date"], how="left")
    p[["n_hours", "n_stations"]] = p[["n_hours", "n_stations"]].fillna(0).astype(int)
    p["pm25"] = p.pm25_raw.where(p.n_hours >= MIN_HOURS)
    # last day in the file (2020-07-01) only has the 00:00 hour
    return p.sort_values(["City", "Date"]).reset_index(drop=True)


def season(dates):
    return pd.Series(pd.DatetimeIndex(dates).month, index=getattr(dates, "index", None)).map(SEASONS).values


def coverage_table(panel, end="2017-12-31"):
    """share of days with a usable pm25 value up to `end` (used to pick cities)"""
    x = panel[panel.Date <= end]
    n_days = (pd.Timestamp(end) - pd.Timestamp("2015-01-01")).days + 1
    t = x.groupby("City").agg(days_with_pm25=("pm25", "count"),
                              first_day=("Date", "min"),
                              median_stations=("n_stations", "median"))
    t["coverage"] = (t.days_with_pm25 / n_days).round(3)
    return t.sort_values("coverage", ascending=False)


if __name__ == "__main__":
    allc = load_city_day().City.unique().tolist()
    print(coverage_table(daily_panel(allc)).to_string())
