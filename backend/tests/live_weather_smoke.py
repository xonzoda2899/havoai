"""Look at the REAL live weather (needs internet). Run from the backend folder:  python tests/live_weather_smoke.py

1. Fetches the live weather exactly as the app does and prints what the forecast would use.
2. Compares the last days from the FORECAST API with the ARCHIVE API (for days old enough to be in the archive),
   so you can see how different "live-style" weather is from the "archive-style" weather the model was trained on."""
import os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, pandas as pd
import live_weather as lw
from settings import SETTINGS

print(f"Location: {SETTINGS['lat']}, {SETTINGS['lon']} {SETTINGS['tz']}" + ('  (ASSUMPTION, not confirmed)' if SETTINGS['coords_are_assumption'] else ''))
try:
    daily, meta = lw.fetch_live()
except lw.LiveWeatherError as e:
    print('LIVE WEATHER FAILED:', e); sys.exit(1)
u = lw.used_values(daily, meta)
print(f"\nFetched {meta['fetched_at']} (local). Today {meta['today']}, tomorrow {meta['tomorrow']}. Grid point {meta['grid_latitude']}, {meta['grid_longitude']}, elevation {meta['elevation']} m")
for k in ('today', 'tomorrow'):
    print(f'{k:9}', u[k])
for w in meta['warnings']: print('WARNING:', w)
print('\nBoundary layer height of the last 5 days (m):', [round(x) for x in daily['blh_mean'].tail(5)], ' <- should be real numbers, not empty')

# forecast API vs archive on days that are old enough for the archive (it lags about 5 days)
end = pd.Timestamp(meta['today']) - pd.Timedelta(days=9); start = end - pd.Timedelta(days=14)
try:
    arc = lw.fetch_archive(start.date(), end.date()).set_index('date'); fc = daily.set_index('date')
    rows = []
    for c in lw.COLUMNS:
        a, b = arc[c], fc[c].reindex(arc.index); both = a.notna() & b.notna()
        rows.append((c, float((a[both] - b[both]).abs().mean()), float((a[both] - b[both]).abs().max()), int(both.sum())))
    print(f'\nForecast API vs archive, {start.date()} to {end.date()} (mean and max absolute difference):')
    for c, m, x, n in rows: print(f'  {c:16} mean {m:8.3f}   max {x:8.3f}   ({n} days)')
    print('Small differences are expected: the model was trained on archive-style weather.')
except lw.LiveWeatherError as e:
    print('\nArchive comparison skipped:', e)
