"""Features for a forecast issued at 18:00 IST on day D for the mean of day D+1.

Assumption: the city-day mean for D-1 is published by the evening of D (one day
delay). The mean for D is not complete at 18:00, so nothing from D is used.
Everything below only looks at days <= D-1. No interpolation; gaps stay gaps and
the model gets "age of last value" instead.
"""
import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 7]          # lag k = day D-k
WINDOWS = [3, 7, 14, 28]     # windows ending at D-1
MAX_AGE = 3                  # persistence needs a value from D-1, D-2 or D-3

FEATURES = ([f"lag{k}" for k in LAGS] + [f"mean{w}" for w in WINDOWS] +
            ["std7", "last_obs", "age_last", "n_obs28", "clim", "stations_lag1",
             "doy_sin", "doy_cos", "dow"])


def climatology(dates, values, target_dates, issue_dates, half_width=15):
    """mean of earlier years' values within +-half_width days of the target's
    day of year, using only days <= issue_date - 1. Slow but simple."""
    s = pd.Series(values, index=dates).dropna()
    doy = s.index.dayofyear.values
    out = np.full(len(target_dates), np.nan)
    for i, (t, d) in enumerate(zip(target_dates, issue_dates)):
        avail = s.index <= d - pd.Timedelta(days=1)
        # only previous years, so the window around the target itself is not used
        prev = s.index.year < t.year
        dd = np.abs(doy - t.dayofyear)
        dd = np.minimum(dd, 365 - dd)
        m = avail & prev & (dd <= half_width)
        if m.any():
            out[i] = s.values[m].mean()
    return out


def city_features(p):
    """p: daily panel of ONE city (continuous dates). Returns one row per origin D."""
    p = p.sort_values("Date").reset_index(drop=True)
    y = p["pm25"]
    # y = p["pm25"].interpolate()   # NO - uses the value after the gap = future (notebook 02)
    # value known at D is y shifted by one day (D-1)
    known = y.shift(1)
    f = pd.DataFrame({"City": p.City, "origin": p.Date})
    f["target_date"] = f.origin + pd.Timedelta(days=1)
    f["y"] = y.shift(-1)                       # pm25 of D+1
    f["n_hours_target"] = p.n_hours.shift(-1)
    for k in LAGS:
        f[f"lag{k}"] = y.shift(k)
    for w in WINDOWS:
        f[f"mean{w}"] = known.rolling(w, min_periods=1).mean()
    f["std7"] = known.rolling(7, min_periods=3).std()
    f["n_obs28"] = known.rolling(28, min_periods=1).count()
    # last value and its age (past only, like a forward fill with a counter)
    last_date = p.Date.where(y.notna()).ffill().shift(1)
    f["last_obs"] = known.ffill()
    f["age_last"] = (p.Date - last_date).dt.days
    f["stations_lag1"] = p.n_stations.shift(1)
    doy = f.target_date.dt.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f["dow"] = f.target_date.dt.dayofweek
    f["clim"] = climatology(p.Date, y.values, f.target_date, f.origin)
    return f


def build(panel):
    return pd.concat([city_features(g) for _, g in panel.groupby("City")], ignore_index=True)


def persistence(f):
    return f.last_obs.where(f.age_last <= MAX_AGE)
