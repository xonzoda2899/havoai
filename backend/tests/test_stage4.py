"""Stage 4 checks: live PM2.5 and the live forecast. Run from the backend folder:  python tests/test_stage4.py
Uses the REAL feed answer the team pasted on 2026-12-08 (tests/fixtures/waqi_feed_real_2026-12-08.json) and FAKE
network calls. It proves parsing, safety checks, error messages and the whole live path up to the model.
It cannot prove that the real services behave tomorrow as they did today: run the app once on the laptop."""
import copy, json, os, sys, warnings
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
import numpy as np, pandas as pd, requests
from fastapi.testclient import TestClient
import app as A, live_pm25 as lp, live_weather as lw

results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(('PASS ' if ok else 'FAIL ') + name + (f'  [{info}]' if info else ''))

REAL = json.load(open(os.path.join(HERE, 'fixtures', 'waqi_feed_real_2026-12-08.json')))['data']
MEASURED = datetime.fromtimestamp(REAL['time']['v'], tz=timezone.utc)
NOW = MEASURED + timedelta(hours=1)                         # "now" = one hour after the real reading

def err(data, now=NOW):
    try: lp.parse_feed(data, now); return None
    except lp.LivePM25Error as e: return str(e)

# ---------- 1. the real answer
out = lp.parse_feed(REAL, NOW); v, m = out['values'], out['meta']
check('real feed: the 3 daily values are 140, 94, 87 (2 days ago, yesterday, today)', [v[pd.Timestamp(d)] for d in ('2026-12-06', '2026-12-07', '2026-12-08')] == [140, 94, 87], str(list(v.values())))
check('real feed: today is 2026-12-08, station named, age 1 hour', m['today'] == '2026-12-08' and 'US Embassy' in m['station'] and m['age_hours'] == 1.0 and m['station_id'] == 11219)
check('real feed: warns that live PM2.5 is missing and that today is partial', any('not reporting a live PM2.5' in w for w in m['warnings']) and any('average so far' in w for w in m['warnings']))
check('real feed: history holds only days up to today (AQICN predictions are left out)', [h['date'] for h in m['history']] == ['2026-12-06', '2026-12-07', '2026-12-08'])
d = copy.deepcopy(REAL); d['iaqi']['pm25'] = {'v': 90}; check('no "not reporting" warning when the station does report PM2.5', not any('not reporting' in w for w in lp.parse_feed(d, NOW)['meta']['warnings']))

# ---------- 2. safety checks on the parsed data
check('older than 36 hours -> refused', 'hours old' in (err(REAL, MEASURED + timedelta(hours=40)) or ''), err(REAL, MEASURED + timedelta(hours=40)))
check('35 hours old is still accepted', err(REAL, MEASURED + timedelta(hours=35)) is None)
d = copy.deepcopy(REAL); d['forecast']['daily']['pm25'] = [r for r in d['forecast']['daily']['pm25'] if r['day'] != '2026-12-07']
e = err(d); check('missing yesterday -> message names yesterday and the date', e and 'yesterday' in e and '2026-12-07' in e, e)
d = copy.deepcopy(REAL); d['forecast']['daily']['pm25'] = [r for r in d['forecast']['daily']['pm25'] if r['day'] != '2026-12-08']
e = err(d); check('missing today -> message names today', e and 'today' in e, e)
d = copy.deepcopy(REAL); d['forecast']['daily']['pm25'][1]['avg'] = 700
e = err(d); check('PM2.5 = 700 -> refused as out of range', e and '700' in e and '0 to 500' in e, e)
d = copy.deepcopy(REAL); d['forecast']['daily']['pm25'][1]['avg'] = -3
check('negative PM2.5 -> refused', err(d) is not None)
d = copy.deepcopy(REAL); del d['forecast']; e = err(d); check('no daily list -> clear message', e and 'no daily PM2.5' in e, e)
d = copy.deepcopy(REAL); d['forecast']['daily']['pm25'] = [{'day': 'x'}, 'junk']; check('garbage rows in the list -> clear message, no crash', err(d) is not None)
d = copy.deepcopy(REAL); del d['time']; e = err(d); check('no timestamp -> refused', e and 'timestamp' in e, e)
d = copy.deepcopy(REAL); d['time']['tz'] = 'abc'; check('unreadable time zone -> clear message', 'time zone' in (err(d) or ''))
d = copy.deepcopy(REAL); d['idx'] = 99; check('different station number -> warning', any('differs' in w for w in lp.parse_feed(d, NOW)['meta']['warnings']))

# ---------- 3. talking to AQICN (fake network); the token must never leak
SECRET = 'SECRET0123456789abcdef0123456789abcdef01'
class Resp:
    def __init__(self, data, status=200, bad=False): self.data, self.status_code, self.bad = data, status, bad
    def json(self):
        if self.bad: raise ValueError('x')
        return self.data
def feed_error(**kw):
    lp.SETTINGS['waqi_token'] = SECRET
    with patch('live_pm25.requests.get', **kw):
        try: lp._get_feed(); return None
        except lp.LivePM25Error as e: return str(e)
lp.SETTINGS['waqi_token'] = ''
try: lp._get_feed(); e = None
except lp.LivePM25Error as ex: e = str(ex)
check('no token set -> tells where to put it', e and 'WAQI_TOKEN' in e and '.env' in e, e)
e = feed_error(return_value=Resp({'status': 'error', 'data': 'Invalid key'})); check('"Invalid key" -> clear message', e and 'rejected the token' in e, e)
e = feed_error(return_value=Resp({'status': 'error', 'data': {'message': 'Unknown station'}})); check('other AQICN error text is passed on', e and 'Unknown station' in e, e)
e = feed_error(side_effect=requests.ConnectionError(f'HTTPSConnectionPool: /feed/@11219/?token={SECRET}')); check('connection error -> clear message WITHOUT the token', e and 'Could not reach' in e and SECRET not in e, e)
e = feed_error(side_effect=requests.Timeout()); check('timeout -> clear message', e and 'in time' in e, e)
e = feed_error(return_value=Resp(None, 502, bad=True)); check('unreadable answer -> clear message', e and 'unreadable' in e and '502' in e, e)
e = feed_error(return_value=Resp([1, 2])); check('answer that is not an object -> clear message', e and 'unexpected' in e, e)
lp.SETTINGS['waqi_token'] = SECRET
with patch('live_pm25.requests.get', return_value=Resp({'status': 'ok', 'data': REAL})) as g: lp._get_feed()
check('request sends the token as a parameter to the documented feed address', g.call_args.args[0] == 'https://api.waqi.info/feed/@11219/' and g.call_args.kwargs['params'] == {'token': SECRET})

# ---------- 4. the live API (fake AQICN and fake Open-Meteo)
LOCAL_TODAY = lw._local_today({'utc_offset_seconds': 18000})
def fresh_feed():
    """The real answer, moved so that its 'today' is the real today and its reading is 1 hour old."""
    d = copy.deepcopy(REAL); shift = LOCAL_TODAY - pd.Timestamp('2026-12-08')
    for pol in d['forecast']['daily']:
        for r in d['forecast']['daily'][pol]: r['day'] = str((pd.Timestamp(r['day']) + shift).date())
    t = datetime.now(timezone.utc) - timedelta(hours=1); d['time'].update(v=int(t.timestamp()), iso=t.isoformat()); return d
def fake_weather(n_past=30, today=LOCAL_TODAY):
    days = pd.date_range(today - pd.Timedelta(days=n_past), today + pd.Timedelta(days=1)); times = pd.date_range(days[0], periods=len(days) * 24, freq='h')
    i = np.arange(len(times)); hr, dn = i % 24, i // 24
    v = {'temperature_2m': 2 + 8 * np.sin(2 * np.pi * (hr - 9) / 24), 'relative_humidity_2m': 75 + 10 * np.cos(2 * np.pi * hr / 24), 'surface_pressure': 962 + 0 * hr,
         'wind_speed_10m': 5 + 3 * np.sin(2 * np.pi * hr / 24) ** 2, 'wind_direction_10m': (40 + 6 * hr) % 360, 'precipitation': 0.0 * hr, 'boundary_layer_height': 60 + 90 * np.clip(np.sin(2 * np.pi * (hr - 6) / 24), 0, None)}
    return {'latitude': 41.3, 'longitude': 69.3, 'elevation': 449.0, 'utc_offset_seconds': 18000, 'hourly_units': {'temperature_2m': '°C', 'relative_humidity_2m': '%', 'surface_pressure': 'hPa', 'wind_speed_10m': 'km/h', 'wind_direction_10m': '°', 'precipitation': 'mm', 'boundary_layer_height': 'm'},
            'hourly': {'time': [t.strftime('%Y-%m-%dT%H:%M') for t in times], **{k: [round(float(x), 3) for x in a] for k, a in v.items()}}}
def routes(pm=None, wx=None, pm_exc=None, wx_exc=None):
    """Fake requests.get for both services, chosen by address."""
    def get(url, **kw):
        if 'waqi' in url:
            if pm_exc: raise pm_exc
            return Resp({'status': 'ok', 'data': pm or fresh_feed()})
        if wx_exc: raise wx_exc
        return Resp(wx or fake_weather())
    return get
def reset(): lw._cache.update(at=0.0, key=None); lw.STATUS.update(last_ok=None, last_error=None); lp.STATUS.update(last_ok=None, last_error=None)
c = TestClient(A.app, raise_server_exceptions=False); lp.SETTINGS['waqi_token'] = SECRET; blobs = []

reset()
with patch('requests.get', routes()):
    r = c.get('/api/forecast'); j = r.json(); blobs.append(r.text)
check('live forecast works end to end', r.status_code == 200 and j['source'] == 'live' and j['forecast_for'] == str((LOCAL_TODAY + pd.Timedelta(days=1)).date()), f"{j.get('pm25_aqi')} {j.get('category')}, {j.get('cause')}")
check('live forecast: number is plausible for PM2.5 140, 94, 87 (fake weather, so only the plumbing is proven)', 20 < j['pm25_aqi'] < 400)
check('live forecast: answer has all fields from the guide', all(k in j for k in ('forecast_for', 'pm25_aqi', 'category', 'cause', 'cause_probability', 'cause_is_estimate', 'inputs_as_of', 'source')) and j['cause_is_estimate'] is True)
check('live forecast: shows the 3 PM2.5 values and the weather it used', [x['pm25'] for x in j['pm25_used']] == [140, 94, 87] and 'wind_speed_mean' in j['weather_used']['tomorrow'] and 'blh_mean' in j['weather_used']['today'])
check('live forecast: carries the warnings and the station name', any('average so far' in w for w in j['warnings']) and 'US Embassy' in j['station'])
check('live forecast: location flagged as assumption until confirmed in .env', j['location_is_assumption'] is True)
with patch('requests.get', routes()):
    h = c.get('/api/history?days=14').json(); hz = c.get('/api/health'); blobs.append(hz.text)
check('/api/history gives the days the source has (3)', [x['pm25'] for x in h['days']] == [140, 94, 87], str(h['days']))
hj = hz.json(); check('/api/health: both sources ok, token marked as set, token value absent', hj['live']['pm25_ok'] is True and hj['live']['weather_ok'] is True and hj['live']['pm25_token_set'] is True and SECRET not in hz.text)

reset()
with patch('requests.get', routes(pm_exc=requests.ConnectionError(f'?token={SECRET}'))):
    r = c.get('/api/forecast'); blobs.append(r.text)
check('AQICN down -> 503, message, fallback modes, no token', r.status_code == 503 and 'Past date or Manual' in r.json()['detail'] and r.json()['fallback'] == ['past', 'manual'] and SECRET not in r.text, r.json()['detail'][:70])
reset()
with patch('requests.get', routes(wx_exc=requests.Timeout())):
    r = c.get('/api/forecast')
check('Open-Meteo down -> 503, message, fallback modes', r.status_code == 503 and 'weather' in r.json()['detail'] and 'Past date or Manual' in r.json()['detail'])
reset(); old = fresh_feed(); old['time']['v'] -= 48 * 3600
with patch('requests.get', routes(pm=old)):
    r = c.get('/api/forecast')
check('PM2.5 older than 36 h -> warning instead of a forecast', r.status_code == 503 and 'hours old' in r.json()['detail'] and 'pm25' not in r.json(), r.json()['detail'][:70])
reset(); bad = fresh_feed(); bad['forecast']['daily']['pm25'][1]['avg'] = 900
with patch('requests.get', routes(pm=bad)):
    r = c.get('/api/forecast')
check('PM2.5 out of range -> refused', r.status_code == 503 and 'outside' in r.json()['detail'])
reset(); tomorrow_feed = fresh_feed()
with patch('requests.get', routes(pm=tomorrow_feed, wx=fake_weather(today=LOCAL_TODAY - pd.Timedelta(days=1)))):
    r = c.get('/api/forecast')
check('weather data that does not cover today and tomorrow -> clear message, no forecast', r.status_code == 503 and r.json().get('available') is False, r.json()['detail'][:70])
reset()
with patch('requests.get', routes(pm_exc=requests.Timeout())):
    hz = c.get('/api/health').json(); c.get('/api/forecast'); hz2 = c.get('/api/health').json()
check('/api/health after a PM2.5 failure: pm25_ok false with the error', hz2['live']['pm25_ok'] is False and 'did not answer' in hz2['live']['last_pm25_error'])

# ---------- 5. the other modes still work, and manual mode now uses live weather for recent dates
check('past mode unchanged (2025-01-15 = 162.8)', c.get('/api/forecast/past', params={'date': '2025-01-15'}).json()['pm25_aqi'] == 162.8)
def manual(date, pm=(140, 94, 87)): return c.post('/api/forecast/manual', json={'date': date, 'pm25_two_days_ago': pm[0], 'pm25_yesterday': pm[1], 'pm25_today': pm[2]})
reset()
with patch('live_weather.requests.get', routes()):
    r = manual(str(LOCAL_TODAY.date()))
check('manual with today\'s date: 3 PM2.5 numbers + live weather -> forecast', r.status_code == 200 and any('live weather' in w for w in r.json()['warnings']), f"{r.json().get('pm25_aqi')}")
reset()
with patch('live_weather.requests.get', routes(wx_exc=requests.ConnectionError())):
    r = manual(str(LOCAL_TODAY.date()))
check('manual with today\'s date and no weather source -> lists exactly what to enter', r.status_code == 422 and 'today: temp_mean' in r.json()['detail'], r.json()['detail'][:70])
check('no response ever contained the token', not any(SECRET in b for b in blobs))
print(f'\n{sum(results)}/{len(results)} checks passed'); sys.exit(0 if all(results) else 1)
