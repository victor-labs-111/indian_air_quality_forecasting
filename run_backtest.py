import numpy as np
import pandas as pd

from aqf import data, features

CITIES = ["Delhi", "Lucknow", "Chennai"]

panel = data.daily_panel(CITIES)
feats = features.build(panel)
print(feats.shape)

test = feats[feats.origin.between("2018-01-01", "2020-06-29")].copy()
test["persistence"] = features.persistence(test)
test = test[test.y.notna() & test.persistence.notna()]
for c, g in test.groupby("City"):
    print(c, len(g), "MAE", round((g.persistence - g.y).abs().mean(), 2))
