import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import FEATURES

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


# def split_test(feats, cities, split, end):
#     train = feats[feats.City.isin(cities) & (feats.target_date < split)]
#     test = feats[feats.City.isin(cities) & feats.origin.between(split, end)].copy()
#     model = fit(train)
#     test["pred"] = model.predict(test[FEATURES])
#     return test


def rolling(feats, cities, start, end):
    """refit at the start of every month. only targets that were already
    published at the refit day are used (target_date <= refit day - 1)"""
    test = feats[feats.City.isin(cities) & feats.origin.between(start, end)].copy()
    test["pred"] = np.nan
    for month, idx in test.groupby(test.origin.dt.to_period("M")).groups.items():
        refit_origin = month.start_time
        tr = feats[feats.City.isin(cities) & (feats.target_date <= refit_origin - pd.Timedelta(days=1))]
        model = fit(tr)
        test.loc[idx, "pred"] = model.predict(test.loc[idx, FEATURES])
    return test
