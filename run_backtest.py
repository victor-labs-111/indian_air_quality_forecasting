"""Next-day PM2.5 backtest: persistence vs seasonal average vs LightGBM."""
import json
from pathlib import Path

import pandas as pd

from aqf import backtest, data, features, metrics

OUT = Path("results")
OUT.mkdir(exist_ok=True)

CITIES = ["Delhi", "Lucknow", "Chennai"]   # top 3 by 2015-2017 coverage
START, END = "2018-01-01", "2020-06-29"   # origins; last target day 2020-06-30

panel = data.daily_panel(CITIES)
feats = features.build(panel)

t = backtest.rolling(feats, CITIES, START, END).rename(columns={"pred": "gbm"})
t["persistence"] = features.persistence(t)
t["seasonal_avg"] = t["clim"]
t["eligible"] = metrics.eligible(t)
fc = metrics.add_slices(t)
cols = ["City", "origin", "target_date", "season", "lockdown", "y", "persistence",
        "seasonal_avg", "gbm", "eligible", "age_last", "n_hours_target", "stations_lag1"]
fc[cols].to_csv(OUT / "forecasts.csv", index=False, float_format="%.3f")

main = fc[fc.eligible]
tables = {
    "coverage": metrics.target_coverage(fc),
    "by_city": metrics.summary(main, ["City"]),
    "by_city_season": metrics.summary(main, ["City", "season"]),
    "by_season": metrics.summary(main, ["season"]),
}
for k, tab in tables.items():
    tab.to_csv(OUT / f"{k}.csv", index=False, float_format="%.3f")

overall = metrics.scores(main)
summ = {"cities": CITIES, "origins": [START, END], "eligible_origins_main": int(len(main)),
        "overall_main": {k: round(float(v), 3) for k, v in overall.items()}}
(OUT / "summary.json").write_text(json.dumps(summ, indent=2))
print(json.dumps(summ, indent=2))
print(tables["by_city"].round(2).to_string(index=False))
