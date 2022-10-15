"""Rolling-origin backtest. Model refit at the first origin of every month with
the rows whose target day was already published (target_date <= refit origin - 1)."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import FEATURES, persistence

# PARAMS = dict(objective="regression", learning_rate=0.05, n_estimators=300,
#               num_leaves=31, random_state=0, verbose=-1)
PARAMS = dict(objective="regression", learning_rate=0.03, n_estimators=400,
              num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=2)


def fit(train):
    train = train[train.y.notna()]
    m = lgb.LGBMRegressor(**PARAMS)
    m.fit(train[FEATURES], train.y)
    return m


def rolling(feats, train_cities, test_cities, start, end, frozen_until=None):
    """Monthly refits. If frozen_until is given, fit once on targets <= that date
    and never refit (the 'trained in another period' variant)."""
    test = feats[feats.City.isin(test_cities) & feats.origin.between(start, end)].copy()
    train_pool = feats[feats.City.isin(train_cities)]
    test["pred"] = np.nan
    model = None
    if frozen_until is not None:
        model = fit(train_pool[train_pool.target_date <= frozen_until])
    for month, idx in test.groupby(test.origin.dt.to_period("M")).groups.items():
        refit_origin = month.start_time
        if frozen_until is None:
            tr = train_pool[train_pool.target_date <= refit_origin - pd.Timedelta(days=1)]
            model = fit(tr)
        test.loc[idx, "pred"] = model.predict(test.loc[idx, FEATURES])
    return test


def add_baselines(test):
    test["persistence"] = persistence(test)
    test["seasonal_avg"] = test["clim"]
    return test
