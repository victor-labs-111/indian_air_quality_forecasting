"""Print what the model sees at two consecutive issue times.

python trace_features.py [city] [first_origin]
"""
import sys

import pandas as pd

from aqf import data, features

city = sys.argv[1] if len(sys.argv) > 1 else "Delhi"
o1 = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2019-11-03")
o2 = o1 + pd.Timedelta(days=1)

panel = data.daily_panel([city])
f = features.city_features(panel).set_index("origin")
s = panel.set_index("Date")

lines = [f"{city}: forecasts issued 18:00 IST on {o1.date()} and {o2.date()}", ""]
lines.append("daily means in the file (d = day of the value):")
for d in pd.date_range(o1 - pd.Timedelta(days=7), o2 + pd.Timedelta(days=1)):
    tag = []
    for o in (o1, o2):
        if d <= o - pd.Timedelta(days=1):
            tag.append(f"known at {o.day:02d}")
        elif d == o:
            tag.append(f"incomplete at {o.day:02d}")
        elif d == o + pd.Timedelta(days=1):
            tag.append(f"target of {o.day:02d}")
    lines.append(f"  {d.date()}  pm25={s.pm25[d]:7.2f}  hours={s.n_hours[d]:2d}  stations={s.n_stations[d]:2d}   {', '.join(tag)}")
lines += ["", "features:"]
t = f.loc[[o1, o2], features.FEATURES + ["y"]].T
t.columns = [str(o1.date()), str(o2.date())]
lines.append(t.round(3).to_string())
lines += ["", "lag1 of the second origin = the value that was still missing for the first one;",
          "nothing dated on or after the issue day enters either row (except y, the target)."]
out = "\n".join(lines)
print(out)
