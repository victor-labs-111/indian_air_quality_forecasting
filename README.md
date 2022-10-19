# india-pm25-nextday

Forecasting the **next-day mean PM2.5** (ug/m3) for Delhi, Lucknow and Chennai, plus Hyderabad as a city the
model never saw. Comparing persistence, a seasonal average and LightGBM on exactly the same forecast origins.

Mostly a learning project (lag features, missing data, honest backtesting).

## Data

[Air Quality Data in India (2015-2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india),
version 12 (updated 2020-07-28), CC0, compiled from CPCB data by the Kaggle user rohanrao. Download `archive.zip` and unzip the csv files into
`data/raw/` (not in the repo). sha256 of the archive I used:
`4ce4e048e6698b277b6d8f14d830c1f7434769416302dcdbab4f0826ee750ff9`

What I found out about the files (notebook 01):
- `city_hour` PM2.5 = mean of whichever stations reported that hour; `city_day` = mean of `city_hour` from 00:00 to
  23:00. So a "city" is a changing set of monitors (Delhi: 3-5 stations until 2017, 32-37 from 2018).
- no timezone given; the daily cycle fits local time (IST). Unit ug/m3.
- I only use a day if it has >= 18 hourly values (`MIN_HOURS`).

## Setup

Python 3.10

```
pip install -r requirements.txt
```

## Forecast setup

- issued 18:00 IST on day D, target = mean of day D+1
- day D isn't complete at 18:00, and I assume the day mean of D-1 is published by then (1 day delay). so the
  newest input is D-1, nothing later
- no interpolation of gaps (it leaks, see notebook 02). gaps stay NaN, the model gets the age of the last value
- persistence = last value if it is from D-1, D-2 or D-3, otherwise no forecast
- seasonal average = mean of the earlier years within +-15 days of the target day-of-year
- LightGBM refit at the start of every month on targets already published (expanding window)
- test origins 2018-01-01 .. 2020-06-29. everything is compared on the same "eligible" origins (target observed and
  all three forecasts exist): 2732 for the 3 cities, 911 for Hyderabad

## Run

```
python run_backtest.py                       # ~30 s, writes results/
python trace_features.py > results/feature_trace.txt
pytest
```

notebooks: `01_explore` (data, coverage, AQI vs PM2.5), `02_interpolation_leak`, `03_results`.

## Results (MAE / RMSE in ug/m3, 2018-01 .. 2020-06)

| city | n | persistence | seasonal avg | LightGBM |
| --- | --- | --- | --- | --- |
| Delhi | 911 | 34.6 / 53.6 | 38.1 / 51.3 | 30.4 / 46.4 |
| Lucknow | 910 | 30.8 / 44.1 | 34.4 / 46.6 | 28.0 / 40.1 |
| Chennai | 911 | 14.6 / 23.4 | 21.3 / 26.1 | 14.3 / 20.3 |
| all 3 | 2732 | 26.7 / 42.3 | 31.3 / 42.8 | 24.2 / 37.3 |
| Hyderabad, unseen | 911 | 7.6 / 10.5 | 14.2 / 17.2 | 10.6 / 13.2 |
| Hyderabad, adapted | 911 | 7.6 / 10.5 | 14.2 / 17.2 | 7.5 / 10.2 |

Observed target coverage in the test years: 100% (Lucknow 99.9%, one day missing).

- LightGBM is ~9% better than persistence in MAE overall. Best in winter and summer, no better in post-monsoon
  (Oct-Nov) in Delhi and worse in Lucknow then. Chennai summer: worse than persistence. (`results/by_city_season.csv`)
- winter and post-monsoon errors are 2-4x the monsoon ones in Delhi and Lucknow.
- **unseen city**: trained only on the 3 other cities, LightGBM is 40% worse than persistence on Hyderabad (bias about
  +8 ug/m3). with Hyderabad's history in the training set it's level with persistence. so "adaptation" and "a new city"
  are really different things here.
- a model fit once on 2015-2017 and never refit is worse than persistence in Chennai and Lucknow.
- 25 Mar - 30 Jun 2020 (lockdown period): levels were lower, the seasonal average is far too high, LightGBM's
  advantage over persistence mostly goes away. This only describes how the forecasts behaved. It doesn't say
  what caused the change and nothing here is about health or policy.
- a ridge regression on the same features (`try_ridge.py`) is about as good as LightGBM (better in Lucknow, 26.7).

## Concentration vs AQI

The AQI column is CPCB's composite index (max of pollutant sub-indices, piecewise scale), not a PM2.5 unit.
I forecast the concentration only. The PM2.5 sub-index from my day mean is below the dataset AQI on most days
(notebook 01).

## Limitations

- missing records are mostly in 2015-2016 (= training data); in the test years there are almost no gaps, so the
  test says little about how the model does after gaps (1 eligible origin with D-1 missing).
- station composition changes (Delhi 5 -> 37 stations) are only a feature, not corrected.
- publication delay of 1 day is an assumption, I didn't check when CPCB actually publishes.
- LightGBM params are a guess, not tuned. no weather data (and no weather forecasts) used.
- seasons are by target date; the lockdown comparison is just one window.

## TODO
- [ ] check which change helped on 2022-10-14 (params or stations feature)
- [ ] try Bengaluru as a second unseen city
- [ ] log target?
- [ ] clean up try_ridge.py / maybe make ridge the main candidate
