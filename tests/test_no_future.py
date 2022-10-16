import numpy as np
import pandas as pd
import pytest

from aqf import backtest, features
from aqf.features import FEATURES


def fake_panel(city="X", n=900, seed=0, gaps=True):
    rng = np.random.default_rng(seed)
    d = pd.date_range("2016-01-01", periods=n, freq="D")
    y = 60 + 40 * np.cos(2 * np.pi * d.dayofyear / 365) + rng.normal(0, 10, n)
    p = pd.DataFrame({"City": city, "Date": d, "pm25": y, "n_hours": 24, "n_stations": 3})
    if gaps:
        p.loc[rng.choice(n, 60, replace=False), "pm25"] = np.nan
    return p


def test_changing_tomorrow_does_not_change_todays_features():
    p = fake_panel()
    D = p.Date[700]
    f1 = features.city_features(p).set_index("origin")
    p2 = p.copy()
    future = p2.Date >= D            # today (incomplete) and everything after
    p2.loc[future, "pm25"] = 9999.0
    p2.loc[future, "n_stations"] = 99
    f2 = features.city_features(p2).set_index("origin")
    for o in [D - pd.Timedelta(days=1), D]:
        pd.testing.assert_series_equal(f1.loc[o, FEATURES], f2.loc[o, FEATURES], check_names=False)
    # the next origin does see D
    assert f2.loc[D + pd.Timedelta(days=1), "lag1"] == 9999.0


def test_prediction_unchanged_when_future_changes():
    p = fake_panel()
    f = features.city_features(p)
    model = backtest.fit(f[f.target_date <= "2017-06-30"])
    D = pd.Timestamp("2017-09-10")
    p2 = p.copy()
    p2.loc[p2.Date >= D, "pm25"] *= 5
    f2 = features.city_features(p2)
    a = model.predict(f.loc[f.origin == D, FEATURES])
    b = model.predict(f2.loc[f2.origin == D, FEATURES])
    assert a[0] == b[0]


def test_lags_point_at_the_right_days():
    p = fake_panel(gaps=False)
    f = features.city_features(p).set_index("origin")
    D = p.Date[400]
    assert f.loc[D, "lag1"] == p.set_index("Date").pm25[D - pd.Timedelta(days=1)]
    assert f.loc[D, "lag7"] == p.set_index("Date").pm25[D - pd.Timedelta(days=7)]
    assert f.loc[D, "y"] == p.set_index("Date").pm25[D + pd.Timedelta(days=1)]


def test_persistence_age_limit():
    p = fake_panel(gaps=False)
    p.loc[500:505, "pm25"] = np.nan      # 6 missing days
    f = features.city_features(p)
    pers = features.persistence(f)
    # origin at index 503: last value at 499 -> age 4 -> no forecast
    assert f.age_last[503] == 4 and np.isnan(pers[503])
    assert f.age_last[502] == 3 and pers[502] == p.pm25[499]


def test_climatology_uses_only_earlier_years_and_past():
    p = fake_panel(gaps=False)
    p2 = p.copy()
    p2.loc[p2.Date.dt.year == 2017, "pm25"] = -1000   # same year as the target
    f1 = features.city_features(p).set_index("origin")
    f2 = features.city_features(p2).set_index("origin")
    o = pd.Timestamp("2017-12-01")
    assert f1.loc[o, "clim"] == pytest.approx(f2.loc[o, "clim"])
    assert np.isnan(f1.loc[pd.Timestamp("2016-03-01"), "clim"])   # no earlier year yet
