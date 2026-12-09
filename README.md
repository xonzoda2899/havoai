# HavoAI: next-day air quality forecast for Tashkent

**Problem.** In winter, Tashkent's air can go from acceptable to unhealthy within a day, mostly because of heating and temperature inversions.
Air quality apps show the air *now*; people need to plan for *tomorrow*.
**Solution.** HavoAI forecasts tomorrow's PM2.5 (in AQI units) and the likely driver (heating with inversion, traffic, dust, mixed, no episode)
from the last days of PM2.5 and the weather forecast. The forecasting models are written and trained by the team in PyTorch.

Course: Artificial Intelligence [202602-SOC4040], Inha University in Tashkent, Fall 2026.

## Team

| Name | Student ID | Part of the work |
| Name | Student ID | Part of the work |
|---|---|---|
| Xonzoda Qutbillayeva | U2310214 | Cause labels and analysis; web UI, model loading, input checks, repo and demo backup video |
| Samira Ikromova | U2310096 | Baselines and our own MLP; our own GRU, driver classification head, ablations, experiment log |
| Dilyoraxon Bozorova | U2310064 | Baselines and our own MLP; our own GRU, driver classification head, ablations, experiment log |
| Xadiyja Norboyeva | U2310187 | Cause labels and analysis; web UI, model loading, input checks, repo and demo backup video |
| Marjona Shadiyeva | U2310241 | Data acquisition: API tokens, history download, live data logging |
| Javohir Qurbonaliyev | U2310212 | Cleaning and pipeline: merge, time alignment, gap filling, outlier removal, features, time-based split |

## Run the demo (about 10 minutes the first time)

Needs Python 3.10 to 3.13 (3.9 should also work) and an internet connection for Live mode. Commands are for macOS/Linux; on Windows use `venv\Scripts\activate`.

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt        # downloads PyTorch, takes a few minutes
cp .env.example .env                   # then put your free AQICN token after WAQI_TOKEN=
uvicorn app:app --port 8000
```

Open <http://localhost:8000>. Next time, activate the venv and run the last command only.

Get the free token at <https://aqicn.org/data-platform/token/> (confirm the email, paste the token into `.env`). `.env` is private and ignored by git.
The app never trains anything: it only loads the saved files in `backend/models/`.

## What the user sees

Three modes, switched at the top right of the page:

- **Live** (opens by default). PM2.5 of the last 3 days from the AQICN station *Tashkent US Embassy* (station 11219) and the weather from Open-Meteo. No typing.
  The page shows the forecast, its category colour, the likely driver, and every value the forecast used.
- **Past date.** Pick a day from 2019-01-10 to 2025-02-24. The page replays that day from the project data and shows the real next day for comparison.
- **Manual.** Type PM2.5 for the last 3 days. Weather comes from the project table or the live weather service; optional fields replace it.

If a live source fails, the page shows a clear message and buttons for the other modes. Inputs are range-checked (PM2.5 0 to 500, temperature -30 to 45 °C, humidity 0 to 100 %, wind and rain not negative), and PM2.5 older than 36 hours is refused.

## Repository

```
backend/    app.py (FastAPI), havoai_core.py (team model code), live_weather.py, live_pm25.py, settings.py,
            models/ (saved weights), havoai_final_dataset_labeled.csv, tests/
frontend/   index.html (the web page, served by the backend)
training/   HavoAI_training.ipynb (data cleaning, experiments, model selection, saving)
results/    experiment_log.csv, ablation.csv, comparison.png
```

## Method

**Target.** The next-day change in log space, `log1p(PM2.5 tomorrow) - log1p(PM2.5 today)`, so "same as today" is the starting point.
**Features (34, `build_features` in `havoai_core.py`).** Recent PM2.5 levels and averages (lags), today's weather and its changes, tomorrow's weather (a forecast in the app),
and calendar information (season, weekend, heating season).
**Cleaning.** Suspicious PM2.5 spikes are removed, only gaps of 2 days or less are filled, and the days are put on a daily grid. The notebook shows before and after examples.
**Own models (PyTorch, `havoai_core.py`).** A residual MLP (2 blocks, 64 units, layer norm, GELU) and a GRU on 7-day sequences, with our own training loop
(AdamW, cosine schedule, early stopping). Each model is an ensemble of 5 seeds, refit on train+validation for the best number of epochs.
**Split.** By time, never random: train 2019-01-01 to 2024-02-29, validation 2024-03-01 to 2024-11-30, test 2024-12-01 to 2025-02-24 (86 days, 83 of them with a PM2.5 value).
**Selection.** By validation MAE only; the test set was looked at once, at the end.

### Experiments (same split and metric for every row, MAE in AQI units)

| # | Approach | What changed | Validation MAE | Test MAE | Selected |
|---|---|---|---|---|---|
| 1 | Persistence (same as today) | baseline | 18.47 | 33.16 | |
| 2 | Monthly climatology | train monthly mean | 34.13 | 32.81 | |
| 3 | Ridge regression | alpha 10, all features | 15.69 | 24.47 | |
| 4 | Gradient boosting (HistGB, library) | depth 3, lr 0.08 | 15.12 | 21.41 | |
| 5 | **Own residual MLP, ensemble of 5** | 64 units, 2 blocks | **13.22** | **20.57** | **yes** |
| 6 | Own GRU, ensemble of 5 | 7-day sequence | 14.58 | 21.87 | |

**Why the MLP.** It has the lowest validation MAE (13.22, against 15.12 for gradient boosting and 14.58 for the GRU). The test result agrees (20.57), and all models beat persistence (33.16) clearly.
**Trade-off and honesty.** The test margin over gradient boosting is small (20.57 against 21.41), and the test set is one winter (86 days). We do not claim a large win over a good baseline.

### Ablation (HistGB, which inputs matter)

| Setting | Features | Validation MAE | Test MAE |
|---|---|---|---|
| all feature groups | 34 | 15.12 | 21.41 |
| without lag features | 26 | 16.62 | 28.02 |
| without today's weather | 20 | 15.82 | 22.22 |
| without tomorrow's weather | 26 | 17.14 | 25.54 |
| without calendar | 30 | 15.20 | 21.53 |
| plus gases, PM10, satellite columns | 37 | 15.27 | 21.59 |
| plus CAMS model features | 39 | 14.82 | 22.90 |

Recent PM2.5 and tomorrow's weather matter most. Gases, PM10 and satellite columns are more than 70% empty and give no gain, so the final model does not use them.

### Driver model

The "likely driver" comes from a gradient boosting classifier (scikit-learn HistGB, chosen on validation macro-F1) trained on **proxy labels**: classes created from physical rules, not measured causes.
The page always says "estimate from our own rules, not a measurement". If the rules use the same weather inputs as the model, the F1 score can look optimistic.

## Limits

- **Tomorrow's weather is a forecast.** Training used archived weather for tomorrow, so live results may be somewhat worse than the test results. Tomorrow's wind and rain move the forecast the most.
- **Live PM2.5 comes from AQICN's daily list** (`forecast.daily.pm25`), which holds two past days, today and AQICN's own predictions. We use the last 3 days.
  Its exact definition (mean or median, and the source of the values) was **not verified** against our training data, which holds whole-number daily values from the AQICN data platform.
  Today's value is the average so far, not a full day, and at times the station reports no live PM2.5 reading (the page then shows a note).
- Live mode has only 3 days of PM2.5, so the model's older lags use an average. Training data had longer histories.
- The test set is one winter and starts in December 2024. The historical PM2.5 data ends on 2025-02-25, so Past date mode stops there.
- 183 days in 2024 had no boundary layer height in the archive and were filled with a climatology value (about 9% of rows).
- Weather coordinates (41.31, 69.28) were not recorded in the training scripts. The live weather code reproduced the training weather on 5 past dates with differences of 0.000.
- Sudden events such as dust storms or fires are hard to predict.

## Data and what is reused

| Item | Source | Use |
|---|---|---|
| PM2.5 (daily, AQI units) | World Air Quality Index project, station Tashkent US Embassy (data platform export, and the live feed in Live mode) | training target and inputs |
| Weather (temperature, humidity, surface pressure, wind, rain, boundary layer height) | Open-Meteo archive and forecast APIs | training inputs and live inputs |
| CAMS air-quality model, Sentinel-5P, gases, PM10 | Open-Meteo and satellite products | ablation only |
| Libraries | PyTorch, scikit-learn (baselines and the driver classifier), pandas, NumPy, FastAPI | |

**Built by the team:** merging and cleaning the data, the feature code, the proxy driver labels, the residual MLP and GRU, the training loop, the experiments and the model selection.
**Reused:** the data above and the libraries.
**Written with an AI assistant (Claude, Anthropic):** the web page, the live-data code (`live_weather.py`, `live_pm25.py`, `app.py`, `settings.py`) and the tests. The team uses the model files and `havoai_core.py` unchanged.

## Tests

```bash
cd backend
python tests/test_stage2.py     # past and manual modes
python tests/test_stage3.py     # live weather (fake answers, no internet)
python tests/test_stage4.py     # live PM2.5 using a real AQICN answer saved as a fixture; the live forecast end to end
python tests/live_weather_smoke.py      # needs internet: real weather values
python tests/replay_check_weather.py    # needs internet: live weather code against the training data on 5 dates
```

## Credits and terms

PM2.5 data: [World Air Quality Index project](https://aqicn.org/), with the US Department of State and Uzhydromet as data sources. Weather: [Open-Meteo.com](https://open-meteo.com/).
WAQI's terms forbid selling the data, using it in paid applications and redistributing it as cached or archived data, and they ask non-profit public use to be notified to the WAQI team by email.
This repository does not store AQICN data from the live feed and the app is meant to run locally for the course demo.
Forecasts are estimates made by a student project and are not official health warnings.
