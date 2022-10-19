# notes

## 2022-10-05
- downloaded the Kaggle dataset (rohanrao/air-quality-data-in-india), version 12 (updated 2020-07-28), CC0.
  archive.zip, 5 csv files. not committing the data.
- city_day PM2.5 = mean of city_hour 00:00-23:00. city_hour = mean of the stations reporting.
- no timezone in the files. diurnal profile says local time (IST) - min in the afternoon.

## 2022-10-06
- usable day = city_day from >= 18 hours (MIN_HOURS). 2020-07-01 has only the 00:00 hour.
- coverage 2015-2017: Delhi .98, Lucknow .87, Chennai .86, Hyderabad .85, Bengaluru .83, rest < .5
  -> Delhi, Lucknow, Chennai. Hyderabad = unseen city later?
- Delhi 3-5 stations until 2017, 32-37 from 2018 (!!). "city" = different monitors over time.

## 2022-10-08
- AQI is NOT pm2.5. it's max of sub-indices (CPCB breakpoints). my PM2.5 sub-index is below the AQI on most days,
  PM10 only explains 0-22% of days. probably different averaging in the dataset. -> forecast concentration only.
- forecast at 18:00 on D for mean of D+1. D is not finished at 18:00 -> lag1 = D-1 (assuming D-1 is published by then).
- persistence (y(D+1) = y(D-1)) on 2018-01-01..2020-06-29: Chennai 14.65, Delhi 34.62, Lucknow 30.8 MAE
- lightgbm, trained once on everything before 2018: Delhi 31.86, Lucknow 28.84 (better than persistence),
  Chennai 15.78 (worse!). results/metrics.csv

## 2022-10-09
- refit every month (expanding window), only with targets published before the refit day.
  Chennai 15.48, Delhi 31.95, Lucknow 28.47. Chennai still worse than persistence. Delhi about the same as one fit.
- seasonal average baseline = mean of earlier years within +-15 days of the target day-of-year (only data
  before the issue day). also as a feature (clim). seasonal avg alone is worse than persistence everywhere.

## 2022-10-11
- BUG: interpolate() before the lags fills a gap with a line to the NEXT value -> at issue time that value
  doesn't exist. (test years have almost no gaps so the numbers barely moved, but training 2015-17 had lots)
- now: no filling. last_obs + age_last (days since last value), mean14/28, std7, n_obs28. persistence only if the
  last value is from D-1..D-3 (MAX_AGE).
- Chennai 14.98 (still a bit worse than persistence 14.65), Delhi 32.76, Lucknow 28.88

## 2022-10-12
- tests: change everything from D on (incl. tomorrow) -> features of origin D must not change. pass.

## 2022-10-13
- notebook 02: how much the interpolation leak "helps" persistence right after gaps (2015-17, 96 origins):
  MAE 28.0 honest vs 17.9 with interpolation. so the leak looks like a 36% improvement that isn't real.

## 2022-10-14
- smaller trees (15 leaves, lr .03, 400 trees, subsample .8) + number of stations at D-1 as a feature
  (Delhi 5 -> 37 stations in 2018). Chennai 14.27 (finally < persistence 14.65), Delhi 30.38, Lucknow 28.05.
  changed both at once, didn't check which one did it. the params are a guess, not tuned (no validation year -
  should use 2017 for that if I tune anything).

## 2022-10-15
- seasons (IMD style): winter DJF, summer MAM, monsoon JJAS, post-monsoon ON. by target date.
- eligible origin = target observed AND persistence, seasonal avg and gbm all exist -> all compared on the same
  origins. 2732 of 2733 (Lucknow misses one target day).
- winter/post-monsoon MAE 2-4x monsoon in Delhi and Lucknow. gbm no better than persistence in post-monsoon
  (Delhi) and worse in Lucknow post-monsoon and Chennai summer.
- Hyderabad as unseen city: model trained on the 3 cities only -> 40% WORSE than persistence (bias +8, it learned
  dirtier cities). with Hyderabad's own history in training ("adapted") it's equal to persistence (+1%).
- frozen model (fit once on <= 2017, never refit): worse than persistence in Chennai and Lucknow.
- lockdown window (25 Mar - 30 Jun) 2020 vs 2018/2019: seasonal avg way too high, gbm advantage gone.
  just describing the forecasts, not saying what caused anything.
- only 1 eligible origin with lag1 missing in the test years, so the gap slice says nothing.

## 2022-10-16
- results notebook with plots.
- trace_features.py: what the model sees on two days in a row (Delhi 3 and 4 Nov 2019, the 582 ug/m3 day).
  the 582 value appears as lag1 only on the 4th. results/feature_trace.txt
- test: a fitted model gives exactly the same prediction for D when D and later days are changed.

## 2022-10-18
- try_ridge.py: ridge on the same features (median impute + scaling), same origins:
  Chennai 14.30, Delhi 30.50, Lucknow 26.70 (gbm 14.27 / 30.38 / 28.05). so a linear model is about as good,
  better in Lucknow. the gbm isn't buying much. keeping gbm in the main results for now, should mention it.

## 2022-10-19
- README + requirements. pinned what I have installed (python 3.10.8).
