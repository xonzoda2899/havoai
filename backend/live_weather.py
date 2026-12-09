"""Live weather from Open-Meteo, turned into the same daily columns as the training CSV.

How the numbers are made (this matches how the team rebuilt its CSV from the raw hourly file):
  hourly values (local time) -> per day: mean / min / max, wind direction as the MEAN of hourly sin and cos,
  precipitation summed. Units: deg C, %, hPa (surface pressure), km/h, mm, m.
Every problem raises LiveWeatherError with a message that can be shown to the user as it is.
"""
import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from settings import SETTINGS

FORECAST_URL = 'https://api.open-meteo.com/v1/forecast'
ARCHIVE_URL = 'https://archive-api.open-meteo.com/v1/archive'     # only used by the replay check
HOURLY = ['temperature_2m', 'relative_humidity_2m', 'surface_pressure', 'wind_speed_10m',
          'wind_direction_10m', 'precipitation', 'boundary_layer_height']
UNITS = {'temperature_2m': '°C', 'relative_humidity_2m': '%', 'surface_pressure': 'hPa',
         'wind_speed_10m': 'km/h', 'wind_direction_10m': '°', 'precipitation': 'mm'}   # as in the Open-Meteo docs
BLH_UNITS = {'m', 'meter', 'meters'}        # unit text for boundary_layer_height was not in the docs we read: warn only
RANGES = {'temp_mean': (-30, 45), 'temp_min': (-30, 45), 'temp_max': (-30, 45), 'humidity_mean': (0, 100),
          'pressure_mean': (800, 1100), 'wind_speed_mean': (0, 200), 'precip_sum': (0, 300), 'blh_mean': (0, 6000)}
SOURCE_OF = {'temp_mean': 'temperature_2m', 'temp_min': 'temperature_2m', 'temp_max': 'temperature_2m',
             'humidity_mean': 'relative_humidity_2m', 'pressure_mean': 'surface_pressure',
             'wind_speed_mean': 'wind_speed_10m', 'wind_dir_sin': 'wind_direction_10m',
             'wind_dir_cos': 'wind_direction_10m', 'precip_sum': 'precipitation', 'blh_mean': 'boundary_layer_height'}
FRIENDLY = {'temperature_2m': 'temperature', 'relative_humidity_2m': 'humidity', 'surface_pressure': 'pressure',
            'wind_speed_10m': 'wind speed', 'wind_direction_10m': 'wind direction', 'precipitation': 'rain',
            'boundary_layer_height': 'boundary layer height'}
COLUMNS = list(SOURCE_OF)                    # the 10 weather columns of the CSV
HOURS_PER_DAY = 24                           # Tashkent has no daylight saving; a day needs all 24 hours
PAST_DAYS = 30                               # about the same window the model saw in training
TIMEOUT = 20
CACHE_SECONDS = 300                          # one real call per 5 minutes is plenty

STATUS = {'last_ok': None, 'last_error': None}     # shown by /api/health
_cache = {'at': 0.0, 'key': None, 'value': None}


class LiveWeatherError(Exception):
    pass


# ------------------------------------------------------------------ talking to Open-Meteo
def _get(url, params):
    try:
        resp = requests.get(url, params=params, timeout=TIMEOUT)
    except requests.Timeout:
        raise LiveWeatherError('The weather service (Open-Meteo) did not answer in time.')
    except requests.RequestException:
        raise LiveWeatherError('Could not reach the weather service (Open-Meteo). Check the internet connection.')
    try:
        data = resp.json()
    except ValueError:
        raise LiveWeatherError(f'The weather service sent an unreadable answer (HTTP {resp.status_code}).')
    if not isinstance(data, dict):
        raise LiveWeatherError('The weather service sent an unexpected answer.')
    if resp.status_code != 200 or data.get('error'):       # per the docs, errors are JSON {"error": true, "reason": ...}
        raise LiveWeatherError('The weather service refused the request: ' + str(data.get('reason', f'HTTP {resp.status_code}')))
    return data


def _check_payload(payload):
    """The answer must contain all 7 variables, in the expected units."""
    hourly = payload.get('hourly')
    if not isinstance(hourly, dict) or 'time' not in hourly:
        raise LiveWeatherError('The weather answer has no hourly data.')
    missing = [v for v in HOURLY if v not in hourly]
    if missing:
        raise LiveWeatherError('The weather answer is missing: ' + ', '.join(missing) + '.')
    units = payload.get('hourly_units', {})
    for var, expected in UNITS.items():
        if var in units and units[var] != expected:
            raise LiveWeatherError(f'Unexpected unit for {var}: got "{units[var]}", the model needs "{expected}".')
    warnings = []
    blh_unit = units.get('boundary_layer_height')
    if blh_unit and blh_unit not in BLH_UNITS:
        warnings.append(f'Boundary layer height came in "{blh_unit}", expected metres. Check the values.')
    return warnings


# ------------------------------------------------------------------ hourly -> daily (same recipe as the CSV)
def aggregate_hourly(payload):
    """Returns one row per day with the 10 CSV weather columns and `hours_ok` (all 24 hours present)."""
    _check_payload(payload)
    h = payload['hourly']
    df = pd.DataFrame({v: pd.to_numeric(pd.Series(h[v]), errors='coerce') for v in HOURLY})
    df.index = pd.to_datetime(h['time'])
    rad = np.deg2rad(df['wind_direction_10m'])
    df['s'], df['c'] = np.sin(rad), np.cos(rad)
    day = df.resample('D')
    daily = day.agg(temp_mean=('temperature_2m', 'mean'), temp_min=('temperature_2m', 'min'),
                    temp_max=('temperature_2m', 'max'), humidity_mean=('relative_humidity_2m', 'mean'),
                    pressure_mean=('surface_pressure', 'mean'), wind_speed_mean=('wind_speed_10m', 'mean'),
                    wind_dir_sin=('s', 'mean'), wind_dir_cos=('c', 'mean'),
                    precip_sum=('precipitation', lambda x: x.sum(min_count=1)),
                    blh_mean=('boundary_layer_height', 'mean'))
    hours = df[HOURLY].notna().resample('D').sum()             # how many hours each variable has per day
    for col, src in SOURCE_OF.items():                          # a day with missing hours is not trusted
        daily.loc[hours[src] < HOURS_PER_DAY, col] = np.nan
    daily['hours_ok'] = hours.min(axis=1) >= HOURS_PER_DAY
    # which variables have missing hours that day (used to say exactly what is wrong)
    daily['missing'] = [', '.join(FRIENDLY[v] for v in HOURLY if hours.loc[d, v] < HOURS_PER_DAY) for d in hours.index]
    daily.index.name = 'date'
    return daily.reset_index()


def check_ranges(day_row, label):
    """The values the model will use must be present and plausible."""
    for col in COLUMNS:
        v = day_row[col]
        if pd.isna(v):
            name = 'Boundary layer height' if col == 'blh_mean' else col
            raise LiveWeatherError(f'{name} is missing for {label}. The weather data is incomplete, so no live forecast is made.')
        if col in RANGES and not (RANGES[col][0] <= v <= RANGES[col][1]):
            raise LiveWeatherError(f'{col} for {label} is {v:.1f}, outside the plausible range {RANGES[col]}. The data looks wrong.')


# ------------------------------------------------------------------ live (forecast API)
def _local_today(payload):
    """Today's date at the weather location, from the offset the API reports (no timezone database needed)."""
    offset = int(payload.get('utc_offset_seconds', 0))
    return pd.Timestamp((datetime.now(timezone.utc) + timedelta(seconds=offset)).date())


def fetch_live():
    """One request returns the last days, today and tomorrow (past_days + forecast_days, per the docs)."""
    params = {'latitude': SETTINGS['lat'], 'longitude': SETTINGS['lon'], 'timezone': SETTINGS['tz'],
              'past_days': PAST_DAYS, 'forecast_days': 2, 'hourly': ','.join(HOURLY),
              'wind_speed_unit': 'kmh', 'temperature_unit': 'celsius', 'precipitation_unit': 'mm'}
    payload = _get(FORECAST_URL, params)
    daily = aggregate_hourly(payload)
    today = _local_today(payload)
    tomorrow = today + pd.Timedelta(days=1)
    daily = daily[daily['date'] <= tomorrow].reset_index(drop=True)
    for label, d in (('yesterday', today - pd.Timedelta(days=1)), ('today', today), ('tomorrow', tomorrow)):
        rows = daily[daily['date'] == d]
        if rows.empty:
            raise LiveWeatherError(f'The weather data for {label} ({d.date()}) is not available, so no live forecast is made.')
        if not bool(rows.iloc[0]['hours_ok']):
            raise LiveWeatherError(f'The weather data for {label} ({d.date()}) is incomplete (missing hours: '
                                   f'{rows.iloc[0]["missing"]}), so no live forecast is made.')
        check_ranges(rows.iloc[0], f'{label} ({d.date()})')
    meta = {'fetched_at': (datetime.now(timezone.utc) + timedelta(seconds=int(payload.get('utc_offset_seconds', 0)))).strftime('%Y-%m-%dT%H:%M'),
            'today': str(today.date()), 'tomorrow': str(tomorrow.date()),
            'grid_latitude': payload.get('latitude'), 'grid_longitude': payload.get('longitude'),
            'elevation': payload.get('elevation'), 'warnings': _check_payload(payload)}
    return daily, meta


def get_live_weather():
    """Cached wrapper used by the API. Keeps STATUS up to date for /api/health."""
    key = (SETTINGS['lat'], SETTINGS['lon'], SETTINGS['tz'])
    if _cache['key'] == key and time.time() - _cache['at'] < CACHE_SECONDS:
        return _cache['value']
    try:
        value = fetch_live()
    except LiveWeatherError as e:
        STATUS['last_error'] = str(e)
        raise
    STATUS['last_ok'], STATUS['last_error'] = value[1]['fetched_at'], None
    _cache.update(at=time.time(), key=key, value=value)
    return value


# ------------------------------------------------------------------ helpers for the page and for the model table
def used_values(daily, meta):
    """The weather the forecast is based on, in plain units, so the page can show it."""
    def row(d):
        r = daily[daily['date'] == pd.Timestamp(d)].iloc[0]
        deg = (math.degrees(math.atan2(r['wind_dir_sin'], r['wind_dir_cos'])) + 360) % 360
        return {'temp_mean': r['temp_mean'], 'temp_min': r['temp_min'], 'temp_max': r['temp_max'],
                'humidity_mean': r['humidity_mean'], 'pressure_mean': r['pressure_mean'],
                'wind_speed_mean': r['wind_speed_mean'], 'wind_dir_deg': deg,
                'precip_sum': r['precip_sum'], 'blh_mean': r['blh_mean']}
    return {'today': {k: round(float(v), 1) for k, v in row(meta['today']).items()},
            'tomorrow': {k: round(float(v), 1) for k, v in row(meta['tomorrow']).items()}}


def make_table(weather_daily, pm25_by_date, today):
    """The table the model expects: one row per day up to tomorrow, same columns as the CSV,
    PM2.5 from `pm25_by_date` ({Timestamp: value}), and tomorrow's PM2.5 left empty."""
    today = pd.Timestamp(today)
    t = weather_daily[weather_daily['date'] <= today + pd.Timedelta(days=1)][['date'] + COLUMNS].copy()
    t['pm25'] = t['date'].map(pm25_by_date)
    t.loc[t['date'] > today, 'pm25'] = np.nan
    t['pm25_filled'] = t['pm25']
    return t.reset_index(drop=True)


# ------------------------------------------------------------------ past days (archive API), for the replay check only
def fetch_archive(start_date, end_date):
    params = {'latitude': SETTINGS['lat'], 'longitude': SETTINGS['lon'], 'timezone': SETTINGS['tz'],
              'start_date': str(start_date), 'end_date': str(end_date), 'hourly': ','.join(HOURLY),
              'wind_speed_unit': 'kmh', 'temperature_unit': 'celsius', 'precipitation_unit': 'mm'}
    return aggregate_hourly(_get(ARCHIVE_URL, params))
