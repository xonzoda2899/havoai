"""Stage 2 checks. Run from the backend folder:  python tests/test_stage2.py
Uses the real model files and the CSV. Prints PASS / FAIL for each check."""
import os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pandas as pd, requests
from unittest.mock import patch
import live_weather as lw
from fastapi.testclient import TestClient
import app as A, havoai_core as hc

c = TestClient(A.app, raise_server_exceptions=False)
results = []
def check(name, ok, info=''):
    results.append(ok); print(('PASS ' if ok else 'FAIL ') + name + (f'  [{info}]' if info else ''))

# --- health / meta
h = c.get('/api/health').json()
check('health: models load', h['ok'] and h['models_loaded'], f"pm until {h['pm25_history_until']}, weather until {h['weather_table_until']}")

# --- past mode: matches the guide's tested example (162.8) and the direct model call
r = c.get('/api/forecast/past', params={'date': '2025-01-15'}).json()
check('past 2025-01-15 = 162.8, Unhealthy, heating_inversion', r['pm25_aqi'] == 162.8 and r['category'] == 'Unhealthy' and r['cause'] == 'heating_inversion', f"actual {r['actual']}")
check('past: cause is always flagged as an estimate', r['cause_is_estimate'] is True and r['source'] == 'past')
diffs = []
for d in ['2019-03-05', '2021-12-20', '2023-01-10', '2024-11-30', '2025-02-10']:
    d0 = pd.Timestamp(d); t = A.DF[(A.DF.date <= d0 + A.DAY) & (A.DF.date > d0 - pd.Timedelta(days=30))].copy()
    t.loc[t.date == d0 + A.DAY, ['pm25', 'pm25_filled']] = float('nan')
    try: direct = hc.predict_next(t, 'models')['pm25_aqi']
    except Exception: continue
    got = c.get('/api/forecast/past', params={'date': d}).json().get('pm25_aqi')
    diffs.append(abs(direct - got))
check('past: API equals direct model call on 5 dates', len(diffs) >= 3 and max(diffs) == 0, f'{len(diffs)} compared')
for bad, name in [('2026-01-15', 'after 2025-02-24'), ('2018-01-01', 'before 2019-01-10'), ('not-a-date', 'not a date')]:
    x = c.get('/api/forecast/past', params={'date': bad}); check(f'past rejects {name}', x.status_code == 422 and 'detail' in x.json(), x.json()['detail'][:50])
x = c.get('/api/forecast/past'); check('past: missing date gives a readable error', x.status_code == 422, x.json()['detail'][:60])
gap = A.DF[A.DF.pm25_filled.isna() & A.DF.date.between('2019-02-01', '2025-02-20')].date.iloc[5]
x = c.get('/api/forecast/past', params={'date': str(gap.date())}); check('past: a gap in PM2.5 gives a message, not a crash', x.status_code in (200, 422) and 'detail' in x.json() or x.status_code == 200, str(x.status_code))

# --- manual mode
def man(date, pm=(150, 160, 170), today=None, tomorrow=None):
    return c.post('/api/forecast/manual', json={'date': date, 'pm25_two_days_ago': pm[0], 'pm25_yesterday': pm[1], 'pm25_today': pm[2], 'today': today or {}, 'tomorrow': tomorrow or {}})
d0 = pd.Timestamp('2025-01-15'); act = [float(A.DF.loc[A.DF.date == d0 - k * A.DAY, 'pm25'].iloc[0]) for k in (2, 1, 0)]
m = man('2025-01-15', act).json(); p = c.get('/api/forecast/past', params={'date': '2025-01-15'}).json()
check('manual with the real 3 PM2.5 values equals past mode', abs(m['pm25_aqi'] - p['pm25_aqi']) < 1.5 and m['category'] == p['category'], f"manual {m['pm25_aqi']} vs past {p['pm25_aqi']}")
x = man('2026-11-20'); check('manual: recent date, only 3 numbers typed', x.status_code == 200, f"{x.json().get('pm25_aqi')} {x.json().get('category')}")
a = man('2026-11-20').json()['pm25_aqi']; b = man('2026-11-20', tomorrow={'wind_speed_mean': 25, 'precip_sum': 10}).json()['pm25_aqi']
check('manual: typing tomorrow\'s wind/rain changes the forecast', a != b, f'{a} -> {b}')
with patch('live_weather.requests.get', side_effect=requests.ConnectionError()):     # live weather unavailable
    lw._cache.update(at=0.0, key=None); x = man('2026-12-07')
check('manual: date without weather lists exactly what to enter', x.status_code == 422 and 'today: temp_mean' in x.json()['detail'], x.json()['detail'][:70])
full_today = dict(temp_mean=2, temp_min=-1, temp_max=5, humidity_mean=75, pressure_mean=962, wind_speed_mean=6, wind_dir_deg=40, precip_sum=0, blh_mean=150)
full_tom = dict(temp_mean=1, wind_speed_mean=5, blh_mean=140, precip_sum=0, humidity_mean=78, pressure_mean=963)
x = man('2026-12-07', today=full_today, tomorrow=full_tom); check('manual: today with all weather typed in works', x.status_code == 200, f"{x.json().get('pm25_aqi')}; {x.json().get('warnings')}")
for name, kw in [('PM2.5 = 600', dict(pm=(150, 160, 600))), ('PM2.5 negative', dict(pm=(-1, 160, 170))), ('humidity 140', dict(date='2026-11-20', tomorrow={'humidity_mean': 140})),
                 ('negative wind', dict(tomorrow={'wind_speed_mean': -3})), ('negative rain', dict(today={'precip_sum': -1})), ('temp 60 C', dict(today={'temp_mean': 60}))]:
    x = man(kw.get('date', '2026-11-20'), kw.get('pm', (150, 160, 170)), kw.get('today'), kw.get('tomorrow')); check(f'manual rejects {name}', x.status_code == 422 and 'detail' in x.json(), x.json()['detail'][:60])
x = c.post('/api/forecast/manual', json={'date': '2026-11-20', 'pm25_today': 'abc'}); check('manual: text instead of numbers gives a readable error', x.status_code == 422 and isinstance(x.json()['detail'], str))
x = man('2030-01-01'); check('manual: far-future date rejected', x.status_code == 422, x.json()['detail'][:50])

# --- live placeholder
import requests
from unittest.mock import patch
import live_weather as lw
lw._cache.update(at=0.0, key=None)
with patch('live_weather.requests.get', side_effect=requests.ConnectionError()):     # no internet needed for this test
    x = c.get('/api/forecast')
check('live: failure gives a clear message and points to the other modes', x.status_code == 503 and 'Past date or Manual' in x.json()['detail'], x.json()['detail'][:60])
print(f'\n{sum(results)}/{len(results)} checks passed'); sys.exit(0 if all(results) else 1)
