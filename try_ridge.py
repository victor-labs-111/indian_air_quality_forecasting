# quick try: is a linear model enough? (same origins as the gbm, monthly refit)
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aqf import data, features
from aqf.features import FEATURES

CITIES = ["Delhi", "Lucknow", "Chennai"]
feats = features.build(data.daily_panel(CITIES))
fc = pd.read_csv("results/forecasts.csv", parse_dates=["origin"])
fc = fc[(fc.run == "rolling") & fc.eligible]

test = feats[feats.origin.between("2018-01-01", "2020-06-29")].copy()
test["ridge"] = np.nan
for month, idx in test.groupby(test.origin.dt.to_period("M")).groups.items():
    tr = feats[(feats.target_date <= month.start_time - pd.Timedelta(days=1)) & feats.y.notna()]
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    m.fit(tr[FEATURES], tr.y)
    test.loc[idx, "ridge"] = m.predict(test.loc[idx, FEATURES])

x = fc.merge(test[["City", "origin", "ridge"]], on=["City", "origin"])
print(len(x))
for c, g in x.groupby("City"):
    print(c, "pers", round((g.persistence - g.y).abs().mean(), 2),
          "ridge", round((g.ridge - g.y).abs().mean(), 2),
          "gbm", round((g.gbm - g.y).abs().mean(), 2))
# print(m[-1].coef_)
