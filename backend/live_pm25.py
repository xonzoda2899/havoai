"""Live PM2.5 from the AQICN (WAQI) station feed: https://api.waqi.info/feed/@11219/?token=...

What the real answer looks like (checked on a real response from the team's token on 2026-12-08):
  data.idx = 11219, data.city.name = "Tashkent US Embassy", data.time = {"iso": ..., "v": <unix seconds>, "tz": "+05:00"},
  data.iaqi = current readings (pm25 can be missing when the station is not reporting it right now),
  data.forecast.daily.pm25 = a list of {"avg", "min", "max", "day"}: 2 past days, today, and AQICN's own predictions after that.
The model needs the daily PM2.5 of the last 3 days (2 days ago, yesterday, today). We read them from that list ("avg").
Every problem raises LivePM25Error with a message that can be shown to the user as it is. The token never appears in a message.
"""
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from settings import SETTINGS

FEED_URL = 'https://api.waqi.info/feed/{station}/'
TIMEOUT = 20
MAX_AGE_HOURS = 36                  # older than this -> no forecast (guide, section 3)
PM_RANGE = (0, 500)
STATUS = {'last_ok': None, 'last_error': None}      # shown by /api/health


class LivePM25Error(Exception):
    pass


def _get_feed():
    token = SETTINGS['waqi_token']
    if not token:
        raise LivePM25Error('No AQICN token is set. Add WAQI_TOKEN=... to the .env file (see README), then restart the server.')
    try:
        resp = requests.get(FEED_URL.format(station=SETTINGS['waqi_station']), params={'token': token}, timeout=TIMEOUT)
    except requests.Timeout:
        raise LivePM25Error('The air quality service (AQICN) did not answer in time.')
    except requests.RequestException:                 # message left out on purpose: it can contain the token
        raise LivePM25Error('Could not reach the air quality service (AQICN). Check the internet connection.')
    try:
        body = resp.json()
    except ValueError:
        raise LivePM25Error(f'The air quality service sent an unreadable answer (HTTP {resp.status_code}).')
    if not isinstance(body, dict):
        raise LivePM25Error('The air quality service sent an unexpected answer.')
    if body.get('status') != 'ok':
        detail = body.get('data')
        detail = detail if isinstance(detail, str) else (detail or {}).get('message', '') if isinstance(detail, dict) else ''
        if 'invalid key' in str(detail).lower():
            raise LivePM25Error('AQICN rejected the token ("Invalid key"). Check WAQI_TOKEN in .env and that the confirmation email was clicked.')
        raise LivePM25Error('The air quality service refused the request: ' + (str(detail)[:120] or f'HTTP {resp.status_code}'))
    if not isinstance(body.get('data'), dict):
        raise LivePM25Error('The air quality answer has no data.')
    return body['data']


def parse_feed(data, now_utc=None):
    """Turn the feed answer into {'values': {Timestamp: pm25}, 'meta': {...}}. `now_utc` is only passed in by tests."""
    now_utc = now_utc or datetime.now(timezone.utc)
    t = data.get('time') or {}
    if not isinstance(t.get('v'), (int, float)):
        raise LivePM25Error('The air quality answer has no timestamp, so its age cannot be checked.')
    measured = datetime.fromtimestamp(t['v'], tz=timezone.utc)
    age_h = (now_utc - measured).total_seconds() / 3600
    if age_h > MAX_AGE_HOURS:
        raise LivePM25Error(f'The latest air quality update is {age_h:.0f} hours old (limit {MAX_AGE_HOURS}). No live forecast is made from old data.')
    tz = t.get('tz', '+00:00')
    try:
        sign = -1 if tz.startswith('-') else 1
        hh, mm = tz.lstrip('+-').split(':')
        offset = sign * timedelta(hours=int(hh), minutes=int(mm))
    except (ValueError, AttributeError):
        raise LivePM25Error('The air quality answer has an unreadable time zone.')
    today = pd.Timestamp((now_utc + offset).date())          # today at the station

    daily = ((data.get('forecast') or {}).get('daily') or {}).get('pm25')
    if not isinstance(daily, list) or not daily:
        raise LivePM25Error('The air quality answer has no daily PM2.5 list, so the last days are unknown.')
    by_day = {}
    for row in daily:
        try:
            by_day[pd.Timestamp(row['day'])] = float(row['avg'])
        except (KeyError, TypeError, ValueError):
            continue
    values, labels = {}, {0: 'today', 1: 'yesterday', 2: '2 days ago'}
    for k in (2, 1, 0):
        day = today - pd.Timedelta(days=k)
        if day not in by_day:
            raise LivePM25Error(f'AQICN gives no daily PM2.5 for {labels[k]} ({day.date()}), so no live forecast is made.')
        v = by_day[day]
        if not (PM_RANGE[0] <= v <= PM_RANGE[1]):
            raise LivePM25Error(f'PM2.5 for {labels[k]} ({day.date()}) is {v:.0f}, outside {PM_RANGE[0]} to {PM_RANGE[1]}. The data looks wrong.')
        values[day] = round(v)                               # the training file holds whole numbers
    warnings = []
    iaqi = data.get('iaqi') or {}
    if 'pm25' not in iaqi:
        warnings.append('The station is not reporting a live PM2.5 reading right now. The daily values come from AQICN\'s daily list.')
    warnings.append('Today\'s PM2.5 is the average so far, not a full day.')
    history = [{'date': str(d.date()), 'pm25': round(v)} for d, v in sorted(by_day.items()) if d <= today]
    city = data.get('city') or {}
    meta = {'as_of': t.get('iso'), 'age_hours': round(age_h, 1), 'today': str(today.date()), 'station': city.get('name'),
            'station_id': data.get('idx'), 'current_aqi': data.get('aqi'), 'warnings': warnings, 'history': history}
    expected = SETTINGS['waqi_station'].lstrip('@')
    if str(data.get('idx')) != expected:
        meta['warnings'].append(f'The station number in the answer ({data.get("idx")}) differs from the one in .env ({expected}).')
    return {'values': values, 'meta': meta}


def get_live_pm25():
    """Fetch and parse. Keeps STATUS up to date for /api/health. Not cached (the service's terms limit caching)."""
    try:
        out = parse_feed(_get_feed())
    except LivePM25Error as e:
        STATUS['last_error'] = str(e)
        raise
    STATUS['last_ok'], STATUS['last_error'] = out['meta']['as_of'], None
    return out
