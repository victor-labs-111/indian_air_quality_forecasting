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
