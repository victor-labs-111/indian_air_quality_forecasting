import numpy as np
import pandas as pd

from aqf import backtest, data, features

CITIES = ["Delhi", "Lucknow", "Chennai"]

panel = data.daily_panel(CITIES)
feats = features.build(panel)
print(feats.shape)

test = backtest.rolling(feats, CITIES, "2018-01-01", "2020-06-29")
test["persistence"] = features.persistence(test)
test["seasonal_avg"] = test["clim"]
test = test[test.y.notna() & test.persistence.notna() & test.seasonal_avg.notna()]

rows = []
for c, g in test.groupby("City"):
    rows.append({"City": c, "n": len(g),
                 "mae_persistence": (g.persistence - g.y).abs().mean(),
                 "mae_seasonal_avg": (g.seasonal_avg - g.y).abs().mean(),
                 "mae_gbm": (g.pred - g.y).abs().mean(),
                 "rmse_persistence": np.sqrt(((g.persistence - g.y) ** 2).mean()),
                 "rmse_seasonal_avg": np.sqrt(((g.seasonal_avg - g.y) ** 2).mean()),
                 "rmse_gbm": np.sqrt(((g.pred - g.y) ** 2).mean())})
res = pd.DataFrame(rows)
print(res)
res.to_csv("results/metrics.csv", index=False)
