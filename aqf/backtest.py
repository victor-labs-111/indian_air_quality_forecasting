import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import FEATURES

PARAMS = dict(objective="regression", learning_rate=0.05, n_estimators=300,
              num_leaves=31, random_state=0, verbose=-1)


def fit(train):
    train = train[train.y.notna()]
    m = lgb.LGBMRegressor(**PARAMS)
    m.fit(train[FEATURES], train.y)
    return m


def split_test(feats, cities, split, end):
    train = feats[feats.City.isin(cities) & (feats.target_date < split)]
    test = feats[feats.City.isin(cities) & feats.origin.between(split, end)].copy()
    model = fit(train)
    test["pred"] = model.predict(test[FEATURES])
    return test
