"""Next-day PM2.5 backtest: persistence vs seasonal average vs LightGBM.

python run_backtest.py      (about a minute on a laptop CPU)
"""
import json
from pathlib import Path

import pandas as pd

from aqf import backtest, data, features, metrics

OUT = Path("results")
OUT.mkdir(exist_ok=True)

CITIES = ["Delhi", "Lucknow", "Chennai"]   # top 3 by 2015-2017 coverage
UNSEEN = "Hyderabad"                       # 4th, never in training for the 'unseen' run
START, END = "2018-01-01", "2020-06-29"   # origins; last target day 2020-06-30
FROZEN_UNTIL = "2017-12-31"

panel = data.daily_panel(CITIES + [UNSEEN])
feats = features.build(panel)
print("feats", feats.shape)  # debug
# print(feats[feats.City == UNSEEN].head())

runs = {
    "rolling": backtest.rolling(feats, CITIES, CITIES, START, END),
    "frozen_2017": backtest.rolling(feats, CITIES, CITIES, START, END, frozen_until=FROZEN_UNTIL),
    "unseen_city": backtest.rolling(feats, CITIES, [UNSEEN], START, END),
    "adapted_city": backtest.rolling(feats, CITIES + [UNSEEN], [UNSEEN], START, END),
}
allf = []
for name, t in runs.items():
    t = backtest.add_baselines(t).rename(columns={"pred": "gbm"})
    t["run"] = name
    t["eligible"] = metrics.eligible(t)
    allf.append(t)
fc = metrics.add_slices(pd.concat(allf, ignore_index=True))
cols = ["run", "City", "origin", "target_date", "season", "lockdown", "y", "persistence",
        "seasonal_avg", "gbm", "eligible", "age_last", "n_hours_target", "stations_lag1"]
fc[cols].to_csv(OUT / "forecasts.csv", index=False, float_format="%.3f")

ev = fc[fc.eligible]
main = ev[ev.run == "rolling"]

tables = {
    "coverage": metrics.target_coverage(fc[fc.run.isin(["rolling", "unseen_city"])]),
    "by_city": metrics.summary(main, ["City"]),
    "by_city_season": metrics.summary(main, ["City", "season"]),
    "by_season": metrics.summary(main, ["season"]),
    "frozen_vs_rolling": metrics.summary(ev[ev.run.isin(["rolling", "frozen_2017"])], ["run", "City"]),
    "unseen_vs_adapted": metrics.summary(ev[ev.run.isin(["unseen_city", "adapted_city"])], ["run"]),
    "gap_slice": metrics.summary(main.assign(lag1_missing=main.age_last > 1), ["lag1_missing"]),
}
# lockdown window vs the same calendar window one year earlier
win = main[main.target_date.dt.strftime("%m-%d").between("03-25", "06-30")]
tables["lockdown"] = metrics.summary(win.assign(year=win.target_date.dt.year), ["City", "year"])

for k, t in tables.items():
    t.to_csv(OUT / f"{k}.csv", index=False, float_format="%.3f")

overall = metrics.scores(main)
summ = {"cities": CITIES, "unseen_city": UNSEEN, "origins": [START, END],
        "eligible_origins_main": int(len(main)),
        "overall_main": {k: round(float(v), 3) for k, v in overall.items()}}
(OUT / "summary.json").write_text(json.dumps(summ, indent=2))
print(json.dumps(summ, indent=2))
print(tables["by_city"].round(2).to_string(index=False))
print(tables["unseen_vs_adapted"].round(2).to_string(index=False))
