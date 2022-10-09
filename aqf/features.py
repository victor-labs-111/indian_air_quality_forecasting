"""Features for a forecast made on day D (evening) for the mean of day D+1.

lag k = value of day D-k. The value of day D is not complete at 18:00 so I start at D-1.
"""
import numpy as np
import pandas as pd

LAGS = range(1, 8)
FEATURES = [f"lag{k}" for k in LAGS] + ["mean3", "mean7", "clim", "doy_sin", "doy_cos", "dow"]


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
    p = p.sort_values("Date").reset_index(drop=True)
    y = p["pm25"].interpolate()   # fill the gaps so the lags exist
    f = pd.DataFrame({"City": p.City, "origin": p.Date})
    f["target_date"] = f.origin + pd.Timedelta(days=1)
    f["y"] = p["pm25"].shift(-1)
    for k in LAGS:
        f[f"lag{k}"] = y.shift(k)
    f["mean3"] = y.shift(1).rolling(3).mean()
    f["mean7"] = y.shift(1).rolling(7).mean()
    # f["mean30"] = y.shift(1).rolling(30).mean()
    doy = f.target_date.dt.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f["dow"] = f.target_date.dt.dayofweek
    f["clim"] = climatology(p.Date, y.values, f.target_date, f.origin)
    return f


def build(panel):
    return pd.concat([city_features(g) for _, g in panel.groupby("City")], ignore_index=True)


def persistence(f):
    return f.lag1
