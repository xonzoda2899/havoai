"""HavoAI backend (Stage 2): Past date and Manual modes work from the CSV; Live mode is a placeholder.

Run:  uvicorn app:app --port 8000
The model code (havoai_core.py) and the saved weights (models/) are used exactly as they are.
Nothing is trained here: predict_next / predict_cause only load the saved files.
"""
import logging, math, os
from typing import Optional
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import havoai_core as hc            # the team's model code (unchanged)
import live_weather as lw          # live weather from Open-Meteo
import live_pm25 as lp             # live PM2.5 from AQICN
from settings import SETTINGS

log = logging.getLogger('havoai')
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, 'models')
DAY = pd.Timedelta(days=1)

# ---- the training table (same format the model expects) ----
DF = pd.read_csv(os.path.join(HERE, 'havoai_final_dataset_labeled.csv'), parse_dates=['date'])
PM_LAST = DF.loc[DF['pm25'].notna(), 'date'].max()          # PM2.5 history ends here (2025-02-25)
WEATHER_LAST = DF.loc[DF[hc.WEATHER].notna().all(axis=1), 'date'].max()   # weather goes on until here
PAST_MIN, PAST_MAX = pd.Timestamp('2019-01-10'), pd.Timestamp('2025-02-24')   # dates the guide allows

app = FastAPI(title='HavoAI')


# ------------------------------------------------------------------ helpers
def fail(message, status=422, **extra):
    """Every error leaves the server as {"detail": "<message the user can read>"} (plus optional extras)."""
    return JSONResponse({'detail': message, **extra}, status_code=status)


def predict(table):
    """Call the two model functions. Returns (forecast, cause) or a JSONResponse with a clear error."""
    try:
        return hc.predict_next(table, MODELS), hc.predict_cause(table, MODELS)
    except ValueError as e:                       # the model's own message (missing / non-numeric input)
        return fail(str(e))
    except (IndexError, KeyError):                # e.g. no PM2.5 at all in the window
        return fail('There is not enough PM2.5 data for that day. Pick another date or use Manual input.')


def answer(forecast, cause, source, pm_date, weather_date, **extra):
    """The response shape suggested in the guide (section 4) plus a few clearly named extras."""
    return {'forecast_for': forecast['forecast_for'], 'pm25_aqi': forecast['pm25_aqi'],
            'category': forecast['category'], 'cause': cause['cause'],
            'cause_probability': cause['probability'], 'cause_is_estimate': True,   # always a proxy label
            'inputs_as_of': {'pm25': pm_date, 'weather': weather_date},
            'source': source, 'model': forecast['model'], **extra}


def parse_date(text):
    try:
        return pd.Timestamp(text).normalize()
    except Exception:
        return None


# ------------------------------------------------------------------ start-up check
STATE = {'models_loaded': False, 'problem': None}
try:                                               # one real prediction proves the model files load
    _d0 = pd.Timestamp('2025-01-15')
    _t = DF[(DF.date <= _d0 + DAY) & (DF.date > _d0 - pd.Timedelta(days=30))].copy()
    _t.loc[_t.date == _d0 + DAY, ['pm25', 'pm25_filled']] = float('nan')
    hc.predict_next(_t, MODELS); hc.predict_cause(_t, MODELS)
    STATE['models_loaded'] = True
except Exception as e:                             # the server still starts, /api/health says what is wrong
    STATE['problem'] = f'{type(e).__name__}: {e}'
    log.exception('Model files could not be loaded')


# ------------------------------------------------------------------ error handlers
@app.exception_handler(RequestValidationError)
async def bad_request(_: Request, exc: RequestValidationError):
    e = exc.errors()[0]
    field = ' > '.join(str(p) for p in e['loc'] if p not in ('body', 'query'))
    return fail(f'Check "{field}": {e["msg"]}')


@app.exception_handler(Exception)
async def unexpected(_: Request, exc: Exception):
    log.exception('Unexpected error')
    return fail('Something went wrong on the server. Try again or switch mode. Details are in the server window.', 500)


# ------------------------------------------------------------------ endpoints
@app.get('/api/health')
def health():
    return {'ok': STATE['models_loaded'], 'models_loaded': STATE['models_loaded'], 'problem': STATE['problem'],
            'forecast_model': 'mlp', 'pm25_history_until': str(PM_LAST.date()),
            'weather_table_until': str(WEATHER_LAST.date()),
            'live': {'weather_ok': None if lw.STATUS['last_ok'] is None and lw.STATUS['last_error'] is None
                     else lw.STATUS['last_error'] is None,
                     'last_weather': lw.STATUS['last_ok'], 'last_weather_error': lw.STATUS['last_error'],
                     'pm25_token_set': bool(SETTINGS['waqi_token']),
                     'pm25_ok': None if lp.STATUS['last_ok'] is None and lp.STATUS['last_error'] is None
                     else lp.STATUS['last_error'] is None,
                     'last_pm25': lp.STATUS['last_ok'], 'last_pm25_error': lp.STATUS['last_error']}}


@app.get('/api/meta')
def meta():
    return {'past_min': str(PAST_MIN.date()), 'past_max': str(PAST_MAX.date()),
            'manual_weather_until': str((WEATHER_LAST - DAY).date())}


@app.get('/api/live/weather')
def live_weather():
    """Live weather the forecast will use: today, tomorrow, and the last days (shown on the page)."""
    try:
        daily, meta = lw.get_live_weather()
    except lw.LiveWeatherError as e:
        return fail(str(e), 503, source='live', fallback=['past', 'manual'])
    days = daily[daily['date'] >= pd.Timestamp(meta['today']) - 7 * DAY]
    table = [{'date': str(r['date'].date()), **{c: round(float(r[c]), 2) for c in lw.COLUMNS}} for _, r in days.iterrows()]
    return {'as_of': meta['fetched_at'], 'weather_for': {'today': meta['today'], 'tomorrow': meta['tomorrow']},
            'used': lw.used_values(daily, meta), 'days': table, 'warnings': meta['warnings'],
            'location': {'latitude': SETTINGS['lat'], 'longitude': SETTINGS['lon'], 'timezone': SETTINGS['tz'],
                         'is_assumption': SETTINGS['coords_are_assumption'],
                         'grid_latitude': meta['grid_latitude'], 'grid_longitude': meta['grid_longitude'],
                         'elevation': meta['elevation']},
            'source': 'Open-Meteo'}


@app.get('/api/forecast')
def live_forecast():
    """Live mode: PM2.5 of the last 3 days from AQICN + weather from Open-Meteo -> the same two model calls as the other modes."""
    fallback = dict(source='live', available=False, fallback=['past', 'manual'])
    try:
        pm = lp.get_live_pm25()
    except lp.LivePM25Error as e:
        return fail(str(e) + ' Use Past date or Manual input instead.', 503, **fallback)
    try:
        daily, wmeta = lw.get_live_weather()
    except lw.LiveWeatherError as e:
        return fail(str(e) + ' Use Past date or Manual input instead.', 503, **fallback)
    today = pd.Timestamp(wmeta['today'])
    if str(today.date()) != pm['meta']['today']:       # both sources must agree on what "today" is
        return fail('The air quality and weather services disagree about today\'s date. Try again in a few minutes.', 503, **fallback)
    table = lw.make_table(daily, pm['values'], today)
    out = predict(table)
    if isinstance(out, JSONResponse):
        return out
    forecast, cause = out
    pmeta = pm['meta']
    return answer(forecast, cause, 'live', pmeta['as_of'], wmeta['fetched_at'],
                  pm25_used=[{'date': str(d.date()), 'pm25': v} for d, v in pm['values'].items()],
                  weather_used=lw.used_values(daily, wmeta), station=pmeta['station'],
                  current_aqi=pmeta['current_aqi'], warnings=pmeta['warnings'] + wmeta['warnings'],
                  location_is_assumption=SETTINGS['coords_are_assumption'])


@app.get('/api/history')
def history(days: int = 14):
    """PM2.5 days the live source provides (up to today). AQICN's list only holds a few past days."""
    try:
        pm = lp.get_live_pm25()
    except lp.LivePM25Error as e:
        return fail(str(e), 503, source='live', fallback=['past', 'manual'])
    days = max(1, min(int(days), 60))
    return {'days': pm['meta']['history'][-days:], 'as_of': pm['meta']['as_of'], 'station': pm['meta']['station'], 'source': 'AQICN'}


@app.get('/api/forecast/past')
def past_forecast(date: str):
    """Replay one day from the CSV (the recipe from the first guide) and show what really happened next."""
    d0 = parse_date(date)
    if d0 is None:
        return fail('Enter a valid date, like 2025-01-15.')
    if not (PAST_MIN <= d0 <= PAST_MAX):
        return fail(f'Pick a date between {PAST_MIN.date()} and {PAST_MAX.date()}.')
    table = DF[(DF.date <= d0 + DAY) & (DF.date > d0 - pd.Timedelta(days=30))].copy()
    tomorrow = table.date == d0 + DAY
    actual = table.loc[tomorrow, 'pm25'].dropna().values
    table.loc[tomorrow, ['pm25', 'pm25_filled']] = float('nan')      # hide the answer from the model
    out = predict(table)
    if isinstance(out, JSONResponse):
        return out
    forecast, cause = out
    a = float(actual[0]) if len(actual) else None
    return answer(forecast, cause, 'past', str(d0.date()), str((d0 + DAY).date()),
                  actual=a, actual_category=hc.aqi_category(a) if a is not None else None)


# ---- Manual mode: 3 PM2.5 numbers are required, weather is optional ----
# Weather is taken from the CSV for that date. Any field typed in overrides the table; for dates the
# table does not cover, the weather fields must be typed in.
class TodayWeather(BaseModel):
    temp_mean: Optional[float] = Field(None, ge=-30, le=45)
    temp_min: Optional[float] = Field(None, ge=-30, le=45)
    temp_max: Optional[float] = Field(None, ge=-30, le=45)
    humidity_mean: Optional[float] = Field(None, ge=0, le=100)
    pressure_mean: Optional[float] = Field(None, ge=800, le=1100)         # hPa (surface pressure)
    wind_speed_mean: Optional[float] = Field(None, ge=0, le=200)          # km/h, like the CSV
    wind_dir_deg: Optional[float] = Field(None, ge=0, le=360)
    precip_sum: Optional[float] = Field(None, ge=0, le=300)               # mm
    blh_mean: Optional[float] = Field(None, ge=0, le=6000)                # m
    yesterday_temp_mean: Optional[float] = Field(None, ge=-30, le=45)
    yesterday_pressure_mean: Optional[float] = Field(None, ge=800, le=1100)


class TomorrowWeather(BaseModel):
    temp_mean: Optional[float] = Field(None, ge=-30, le=45)
    wind_speed_mean: Optional[float] = Field(None, ge=0, le=200)
    blh_mean: Optional[float] = Field(None, ge=0, le=6000)
    precip_sum: Optional[float] = Field(None, ge=0, le=300)
    humidity_mean: Optional[float] = Field(None, ge=0, le=100)
    pressure_mean: Optional[float] = Field(None, ge=800, le=1100)


class ManualRequest(BaseModel):
    date: str                                         # "today" in the user's scenario
    pm25_two_days_ago: float = Field(ge=0, le=500)
    pm25_yesterday: float = Field(ge=0, le=500)
    pm25_today: float = Field(ge=0, le=500)
    today: TodayWeather = TodayWeather()
    tomorrow: TomorrowWeather = TomorrowWeather()


@app.post('/api/forecast/manual')
def manual_forecast(r: ManualRequest):
    d0 = parse_date(r.date)
    if d0 is None:
        return fail('Enter a valid date, like 2026-11-20.')
    if d0 > pd.Timestamp.now().normalize() + pd.Timedelta(days=1) or d0 < pd.Timestamp('2018-12-10'):
        return fail('Pick a date from 2018-12-10 up to tomorrow.')

    # 1. start from the CSV rows of the 30 days up to tomorrow (rows the CSV lacks stay empty)
    idx = pd.date_range(d0 - pd.Timedelta(days=29), d0 + DAY, freq='D')
    t = DF.set_index('date').reindex(idx).rename_axis('date').reset_index()
    at = lambda day: t.index[t.date == day][0]                      # row number of a day
    row0, rowm1, rowt = at(d0), at(d0 - DAY), at(d0 + DAY)

    # 2. the three PM2.5 values typed by the user (both PM columns, like the CSV)
    for day, v in ((d0 - 2 * DAY, r.pm25_two_days_ago), (d0 - DAY, r.pm25_yesterday), (d0, r.pm25_today)):
        t.loc[at(day), ['pm25', 'pm25_filled']] = v
        if 'pm25_flag' in t: t.loc[at(day), 'pm25_flag'] = 'ok'
    t.loc[rowt, ['pm25', 'pm25_filled']] = float('nan')              # tomorrow: always empty

    # 3. weather typed by the user overrides the table
    typed_today = r.today.model_dump(exclude_none=True)
    if 'wind_dir_deg' in typed_today:
        rad = math.radians(typed_today.pop('wind_dir_deg'))
        typed_today['wind_dir_sin'], typed_today['wind_dir_cos'] = math.sin(rad), math.cos(rad)
    yt, yp = typed_today.pop('yesterday_temp_mean', None), typed_today.pop('yesterday_pressure_mean', None)
    for k, v in typed_today.items(): t.loc[row0, k] = v
    if yt is not None: t.loc[rowm1, 'temp_mean'] = yt
    if yp is not None: t.loc[rowm1, 'pressure_mean'] = yp
    for k, v in r.tomorrow.model_dump(exclude_none=True).items(): t.loc[rowt, k] = v

    # 4. check that the weather the model needs is there, and say exactly what is missing
    warnings = []
    for col in ('temp_mean', 'pressure_mean'):                       # yesterday's value is only used for 1-day changes
        if pd.isna(t.loc[rowm1, col]) and pd.notna(t.loc[row0, col]):
            t.loc[rowm1, col] = t.loc[row0, col]
            warnings.append(f'Yesterday\'s {col} was not given, so today\'s value was used (no 1-day change).')
    def find_gaps():
        return [f'today: {c}' for c in hc.WEATHER if pd.isna(t.loc[row0, c])] + \
               [f'tomorrow: {c}' for c in hc.NEXT_W if pd.isna(t.loc[rowt, c])]
    gaps = find_gaps()
    if gaps and abs((d0 - pd.Timestamp.now().normalize()).days) <= 1:     # recent date: try the live weather service
        try:
            live_daily = lw.get_live_weather()[0].set_index('date')
            for row, day in ((rowm1, d0 - DAY), (row0, d0), (rowt, d0 + DAY)):
                if day in live_daily.index:
                    for c in lw.COLUMNS:
                        if pd.isna(t.loc[row, c]): t.loc[row, c] = live_daily.loc[day, c]
            gaps = find_gaps()
            if not gaps: warnings.append('Weather was filled in from the live weather service (Open-Meteo).')
        except lw.LiveWeatherError:
            pass
    if gaps:
        return fail('The weather table has no values for this date. Please enter: ' + ', '.join(gaps) + '.')
    from_table = d0 <= WEATHER_LAST - DAY
    if from_table and not r.today.model_dump(exclude_none=True) and not r.tomorrow.model_dump(exclude_none=True):
        warnings.append('Weather came from the project weather table for these days.')

    out = predict(t)
    if isinstance(out, JSONResponse):
        return out
    forecast, cause = out
    return answer(forecast, cause, 'manual', str(d0.date()), str((d0 + DAY).date()),
                  actual=None, actual_category=None, warnings=warnings)


# ------------------------------------------------------------------ serve the web page (added in a later stage)
FRONT = os.path.join(HERE, '..', 'frontend')
if os.path.isdir(FRONT):
    app.mount('/', StaticFiles(directory=FRONT, html=True), name='site')
