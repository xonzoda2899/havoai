"""Stage 3 checks for the live weather. Run from the backend folder:  python tests/test_stage3.py
These tests use FAKE Open-Meteo answers (no internet needed). They prove the aggregation, the unit and range
checks, the error messages and the link to the model. Whether the real service gives the numbers we expect
is checked separately by tests/replay_check_weather.py (needs internet)."""
import copy, os, sys, warnings
from unittest.mock import patch
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, pandas as pd, requests
from fastapi.testclient import TestClient
import app as A, havoai_core as hc, live_weather as lw
from settings import load_settings, SettingsError

results = []
def check(name, ok, info=''):
    results.append(bool(ok)); print(('PASS ' if ok else 'FAIL ') + name + (f'  [{info}]' if info else ''))

# ---------- a fake Open-Meteo answer with known numbers
TODAY = lw._local_today({'utc_offset_seconds': 18000})          # Tashkent is UTC+5
def fake(n_past=30, today=TODAY):
    days = pd.date_range(today - pd.Timedelta(days=n_past), today + pd.Timedelta(days=1))
    times = pd.date_range(days[0], periods=len(days) * 24, freq='h'); i = np.arange(len(times)); hr, dn = i % 24, i // 24
    v = {'temperature_2m': 3 + 8 * np.sin(2 * np.pi * (hr - 9) / 24) + dn * 0.05, 'relative_humidity_2m': 70 + 15 * np.cos(2 * np.pi * hr / 24),
         'surface_pressure': 962 + 3 * np.sin(dn / 4) + 0 * hr, 'wind_speed_10m': 6 + 4 * np.sin(2 * np.pi * hr / 24) ** 2,
         'wind_direction_10m': (30 + 12 * hr + 7 * dn) % 360, 'precipitation': np.where(hr == 5, 0.4, 0.0) * (dn % 3 == 0),
         'boundary_layer_height': 150 + 250 * np.clip(np.sin(2 * np.pi * (hr - 6) / 24), 0, None)}
    return {'latitude': 41.3, 'longitude': 69.3, 'elevation': 440.0, 'utc_offset_seconds': 18000, 'timezone': 'Asia/Tashkent',
            'hourly_units': {'temperature_2m': '°C', 'relative_humidity_2m': '%', 'surface_pressure': 'hPa', 'wind_speed_10m': 'km/h',
                             'wind_direction_10m': '°', 'precipitation': 'mm', 'boundary_layer_height': 'm'},
            'hourly': {'time': [t.strftime('%Y-%m-%dT%H:%M') for t in times], **{k: [round(float(x), 3) for x in a] for k, a in v.items()}}}

class Resp:
    def __init__(self, data, status=200, bad_json=False): self.data, self.status_code, self.bad = data, status, bad_json
    def json(self):
        if self.bad: raise ValueError('not json')
        return self.data
def run_with(payload=None, status=200, **kw):
    lw._cache.update(at=0.0, key=None)
    with patch('live_weather.requests.get', return_value=Resp(payload, status, **kw)) as g:
        try: return lw.fetch_live(), g
        except lw.LiveWeatherError as e: return str(e), g
def error_of(payload, **kw):
    out, _ = run_with(payload, **kw); return out if isinstance(out, str) else None

# ---------- 1. aggregation equals an independent numpy calculation
p = fake(); (daily, meta), g = run_with(p)
raw = {k: np.array(p['hourly'][k]).reshape(-1, 24) for k in lw.HOURLY}; rad = np.deg2rad(raw['wind_direction_10m'])
exp = {'temp_mean': raw['temperature_2m'].mean(1), 'temp_min': raw['temperature_2m'].min(1), 'temp_max': raw['temperature_2m'].max(1),
       'humidity_mean': raw['relative_humidity_2m'].mean(1), 'pressure_mean': raw['surface_pressure'].mean(1), 'wind_speed_mean': raw['wind_speed_10m'].mean(1),
       'wind_dir_sin': np.sin(rad).mean(1), 'wind_dir_cos': np.cos(rad).mean(1), 'precip_sum': raw['precipitation'].sum(1), 'blh_mean': raw['boundary_layer_height'].mean(1)}
agg = lw.aggregate_hourly(p); worst = max(np.abs(agg[c].to_numpy() - exp[c]).max() for c in lw.COLUMNS)
check('aggregation = independent numpy calculation (all 10 columns, all days)', worst < 1e-9, f'max difference {worst:.1e}')
check('daily table has the CSV column names', all(c in agg for c in ['temp_mean', 'temp_min', 'temp_max', 'humidity_mean', 'pressure_mean', 'wind_speed_mean', 'wind_dir_sin', 'wind_dir_cos', 'precip_sum', 'blh_mean']))
check('table ends tomorrow and includes today', daily['date'].max() == TODAY + pd.Timedelta(days=1) and (daily['date'] == TODAY).any(), meta['today'] + ' / ' + meta['tomorrow'])

# ---------- 2. what we ask Open-Meteo for
params = g.call_args.kwargs['params']; url = g.call_args.args[0]
check('request uses the documented parameters', url == lw.FORECAST_URL and params['timezone'] == 'Asia/Tashkent' and params['past_days'] == 30 and params['forecast_days'] == 2
      and params['wind_speed_unit'] == 'kmh' and set(params['hourly'].split(',')) == set(lw.HOURLY), f"{params['latitude']}, {params['longitude']}")

# ---------- 3. incomplete and bad data
q = fake(); 
for k in lw.HOURLY: q['hourly'][k][-5] = None                        # a hole in tomorrow's hours
e = error_of(q); check('missing hours in tomorrow -> clear message, no forecast', e and 'tomorrow' in e and 'incomplete' in e and 'wind speed' in e, e)
q = fake(); q['hourly']['boundary_layer_height'] = [None] * len(q['hourly']['time'])
e = error_of(q); check('boundary layer height missing -> message names it', e and 'boundary layer height' in e and 'incomplete' in e, e)
q = fake()
q['hourly']['boundary_layer_height'] = [9000.0] * len(q['hourly']['time']); e = error_of(q); check('implausible boundary layer height -> rejected', e and 'blh_mean' in e and 'plausible' in e, e)
q = fake(); q['hourly_units']['wind_speed_10m'] = 'm/s'; e = error_of(q); check('wrong wind unit -> rejected', e and 'wind_speed_10m' in e and 'km/h' in e, e)
q = fake(); q['hourly_units']['surface_pressure'] = 'Pa'; e = error_of(q); check('wrong pressure unit -> rejected', e and 'surface_pressure' in e, e)
q = fake(); del q['hourly']['precipitation']; e = error_of(q); check('missing variable -> names it', e and 'precipitation' in e, e)
q = fake(); q['hourly']['temperature_2m'] = [60.0] * len(q['hourly']['time']); e = error_of(q); check('60 C -> rejected as implausible', e and 'temp_mean' in e, e)
q = fake(); q['hourly']['relative_humidity_2m'] = [140.0] * len(q['hourly']['time']); e = error_of(q); check('humidity 140 -> rejected', e and 'humidity_mean' in e, e)
q = fake(); q['hourly']['wind_speed_10m'] = [-5.0] * len(q['hourly']['time']); e = error_of(q); check('negative wind -> rejected', e and 'wind_speed_mean' in e, e)
q = fake(); q['hourly_units']['boundary_layer_height'] = 'ft'; out, _ = run_with(q); check('odd BLH unit text -> warning only', not isinstance(out, str) and out[1]['warnings'], str(out[1]['warnings'] if not isinstance(out, str) else out))

# ---------- 4. network and service failures
e = error_of({'error': True, 'reason': 'Cannot initialize WeatherVariable from invalid String value x'}, status=400); check('HTTP 400 with reason -> reason shown', e and 'Cannot initialize' in e, e[:70])
e = error_of(None, bad_json=True, status=502); check('unreadable answer -> clear message', e and 'unreadable' in e and '502' in e, e)
e = error_of([1, 2, 3]); check('answer that is not an object -> clear message', e and 'unexpected' in e, e)
for exc, word in [(requests.Timeout(), 'in time'), (requests.ConnectionError(), 'Could not reach')]:
    lw._cache.update(at=0.0, key=None)
    with patch('live_weather.requests.get', side_effect=exc):
        try: lw.fetch_live(); m = None
        except lw.LiveWeatherError as ex: m = str(ex)
    check(f'{type(exc).__name__} -> clear message', m and word in m, m)

# ---------- 5. API endpoints
c = TestClient(A.app, raise_server_exceptions=False)
lw._cache.update(at=0.0, key=None); lw.STATUS.update(last_ok=None, last_error=None)
check('health before any live call: weather_ok is null', c.get('/api/health').json()['live']['weather_ok'] is None)
with patch('live_weather.requests.get', return_value=Resp(fake())) as g:
    r = c.get('/api/live/weather'); c.get('/api/live/weather'); calls = g.call_count
j = r.json()
check('/api/live/weather returns used values, as_of, location', r.status_code == 200 and set(j['used']['today']) >= {'temp_mean', 'wind_speed_mean', 'wind_dir_deg', 'blh_mean'} and 'as_of' in j and j['location']['is_assumption'] is True, f"as_of {j['as_of']}, today wind {j['used']['today']['wind_speed_mean']} km/h, BLH {j['used']['today']['blh_mean']} m")
check('second call within 5 minutes uses the cache (one real request)', calls == 1, f'{calls} request(s)')
check('page gets 8 recent days + today + tomorrow', len(j['days']) == 9, str(len(j['days'])))
h = c.get('/api/health').json(); check('health after success: weather_ok true and last_weather set', h['live']['weather_ok'] is True and h['live']['last_weather'] == j['as_of'])
lw._cache.update(at=0.0, key=None)
with patch('live_weather.requests.get', side_effect=requests.ConnectionError()):
    r = c.get('/api/live/weather'); f = c.get('/api/forecast')
check('weather failure -> 503 with message and fallback modes', r.status_code == 503 and 'Could not reach' in r.json()['detail'] and r.json()['fallback'] == ['past', 'manual'], r.json()['detail'][:60])
check('live forecast on failure tells the user to switch mode', f.status_code == 503 and 'Past date or Manual' in f.json()['detail'] and f.json()['available'] is False)
h = c.get('/api/health').json(); check('health after failure: weather_ok false with the error', h['live']['weather_ok'] is False and h['live']['last_weather_error'])
lw._cache.update(at=0.0, key=None)
import live_pm25 as lp
with patch('live_weather.requests.get', return_value=Resp(fake())):
    lp.SETTINGS['waqi_token'] = ''; f = c.get('/api/forecast')       # weather works, but no AQICN token is set
check('live forecast with working weather but no token says where to put the token', f.status_code == 503 and 'WAQI_TOKEN' in f.json()['detail'] and f.json()['available'] is False)
check('past and manual modes still work', c.get('/api/forecast/past', params={'date': '2025-01-15'}).json()['pm25_aqi'] == 162.8)

# ---------- 6. the table the model needs, built from live-style weather
(daily, meta), _ = run_with(fake())
pm = {TODAY - pd.Timedelta(days=k): v for k, v in ((2, 140.0), (1, 150.0), (0, 160.0))}
t = lw.make_table(daily, pm, TODAY)
check('model table: tomorrow row has empty PM2.5, last 3 days have PM2.5', t.iloc[-1][['pm25', 'pm25_filled']].isna().all() and t.iloc[-4:-1]['pm25'].tolist() == [140.0, 150.0, 160.0])
f, cz = hc.predict_next(t, 'models'), hc.predict_cause(t, 'models')
check('model runs on the live-style table', f['forecast_for'] == meta['tomorrow'] and np.isfinite(f['pm25_aqi']) and cz['cause'] in ['heating_inversion', 'traffic', 'dust', 'mixed_other', 'no_episode'], f"{f['pm25_aqi']} {f['category']}, {cz['cause']} (fake weather, so only the plumbing is tested)")
check('model table needs no extra columns beyond the CSV format', set(t.columns) == {'date', 'pm25', 'pm25_filled', *lw.COLUMNS})

# ---------- 7. settings
check('settings: defaults', load_settings({})['lat'] == 41.31 and load_settings({})['tz'] == 'Asia/Tashkent' and load_settings({})['coords_are_assumption'] is True)
check('settings: .env values override', load_settings({'HAVOAI_LAT': '40.0', 'HAVOAI_LON': '70', 'HAVOAI_COORDS_CONFIRMED': '1', 'WAQI_TOKEN': ' abc '}) == {'lat': 40.0, 'lon': 70.0, 'tz': 'Asia/Tashkent', 'coords_are_assumption': False, 'waqi_token': 'abc', 'waqi_station': '@11219'})
for bad in ({'HAVOAI_LAT': 'abc'}, {'HAVOAI_LAT': '200'}):
    try: load_settings(bad); m = None
    except SettingsError as ex: m = str(ex)
    check(f'settings: bad value {list(bad.values())[0]} -> clear message', m and 'HAVOAI_LAT' in m, m)

# ---------- 8. the replay check script (logic tested with a simulated archive; the real run needs internet)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_check_weather as R
CSV = A.DF
def perfect(start, end):
    d = CSV[(CSV.date >= pd.Timestamp(start)) & (CSV.date <= pd.Timestamp(end))][['date'] + lw.COLUMNS].copy(); d['hours_ok'] = True; return d.reset_index(drop=True)
def shifted(start, end):
    d = perfect(start, end); d['temp_mean'] += 2.0; d['blh_mean'] *= 1.5; return d
def down(start, end): raise lw.LiveWeatherError('The weather service (Open-Meteo) did not answer in time.')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    good = R.replay(CSV, ['2025-01-15', '2023-01-12'], fetch_archive=perfect, pause=0); R.report(good)
    bad = R.replay(CSV, ['2025-01-15'], fetch_archive=shifted, pause=0); R.report(bad)
    err = R.replay(CSV, ['2025-01-15'], fetch_archive=down, pause=0); R.report(err)
check('replay script: matching weather -> OK, zero differences, same forecast', all(R.verdict(r) for r in good) and good[0]['forecast_diff'] == 0 and good[0]['csv'] == 162.8)
check('replay script: weather that differs -> flagged', not R.verdict(bad[0]), 'temperature +2, boundary layer x1.5')
check('replay script: service failure -> message, no crash', err[0]['error'] and 'did not answer' in err[0]['error'])

print(f'\n{sum(results)}/{len(results)} checks passed'); sys.exit(0 if all(results) else 1)
