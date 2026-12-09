"""Replay check for the weather (needs internet). Run from the backend folder:  python tests/replay_check_weather.py

For 5 past dates it asks the Open-Meteo ARCHIVE API for the weather, builds the daily columns with the same
code the live mode uses, and compares them with the weather in the CSV. Then it runs the model twice (CSV
weather vs archive weather) and compares the forecasts.
Because the team's training weather came from an archive file, the numbers should match almost exactly.
If they do, the coordinates in .env are right and the aggregation is right.
Optional: python tests/replay_check_weather.py 2023-01-12 2025-01-15   (your own dates, 2019-01-10 .. 2025-02-24)"""
import os, sys, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, pandas as pd
import havoai_core as hc, live_weather as lw
from settings import SETTINGS

DAY = pd.Timedelta(days=1)
# dates with PM2.5 in the CSV; none of their 30-day windows touch the 2024-01-01..2024-07-01 gap in boundary layer height
DEFAULT_DATES = ['2023-01-12', '2023-11-15', '2024-10-20', '2025-01-15', '2025-02-10']
TOLERANCE = {'temp_mean': 0.15, 'temp_min': 0.2, 'temp_max': 0.2, 'humidity_mean': 1.0, 'pressure_mean': 1.0,
             'wind_speed_mean': 0.3, 'wind_dir_sin': 0.02, 'wind_dir_cos': 0.02, 'precip_sum': 0.1, 'blh_mean': 10.0}
FORECAST_TOLERANCE = 1.0          # AQI points


def csv_table(df, d0):
    """The recipe from the first guide: 30 days up to tomorrow, tomorrow's PM2.5 hidden."""
    t = df[(df.date <= d0 + DAY) & (df.date > d0 - pd.Timedelta(days=30))].copy()
    t.loc[t.date == d0 + DAY, ['pm25', 'pm25_filled']] = float('nan')
    return t


def replay(df, dates, fetch_archive=lw.fetch_archive, pause=1.0, models='models'):
    """Returns a list of result dicts, one per date."""
    out = []
    for text in dates:
        d0 = pd.Timestamp(text); res = {'date': text, 'error': None}
        try:
            t_csv = csv_table(df, d0)
            api = fetch_archive((d0 - pd.Timedelta(days=29)).date(), (d0 + DAY).date()).set_index('date')
            t_api = t_csv.copy().set_index('date')
            diffs = {}
            for col in lw.COLUMNS:
                a, b = api[col].reindex(t_api.index), t_api[col]
                both = a.notna() & b.notna()
                diffs[col] = float((a[both] - b[both]).abs().max()) if both.any() else float('nan')
                res.setdefault('n_missing_api', 0); res['n_missing_api'] += int(a.isna().sum())
                t_api[col] = a.where(a.notna(), b)             # keep the CSV value only where the API has none
            res['diffs'] = diffs
            f_csv, f_api = hc.predict_next(t_csv, models), hc.predict_next(t_api.reset_index(), models)
            res.update(csv=f_csv['pm25_aqi'], api=f_api['pm25_aqi'], forecast_diff=abs(f_csv['pm25_aqi'] - f_api['pm25_aqi']),
                       same_cause=hc.predict_cause(t_csv, models)['cause'] == hc.predict_cause(t_api.reset_index(), models)['cause'])
        except lw.LiveWeatherError as e:
            res['error'] = str(e)
        except (ValueError, IndexError, KeyError) as e:
            res['error'] = f'{type(e).__name__}: {e}'
        out.append(res)
        time.sleep(pause)
    return out


def verdict(res):
    if res['error']: return False
    weather_ok = all(np.isnan(v) or v <= TOLERANCE[c] for c, v in res['diffs'].items())
    return weather_ok and res['forecast_diff'] <= FORECAST_TOLERANCE


def report(results):
    print(f"Location used: {SETTINGS['lat']}, {SETTINGS['lon']} ({SETTINGS['tz']})\n")
    for r in results:
        if r['error']:
            print(f"{r['date']}  ERROR  {r['error']}\n"); continue
        bad = [f"{c} {v:.3f} (limit {TOLERANCE[c]})" for c, v in r['diffs'].items() if not np.isnan(v) and v > TOLERANCE[c]]
        print(f"{r['date']}  {'OK  ' if verdict(r) else 'DIFF'}  forecast CSV {r['csv']:.1f} vs archive {r['api']:.1f}  (difference {r['forecast_diff']:.2f} AQI, same cause: {r['same_cause']})")
        print('            largest weather differences: ' + ', '.join(f'{c} {v:.3f}' for c, v in r['diffs'].items() if not np.isnan(v)))
        if r.get('n_missing_api'): print(f"            note: {r['n_missing_api']} weather cells were missing in the archive answer (CSV values used there)")
        if bad: print('            TOO LARGE: ' + '; '.join(bad))
        print()
    ok = [verdict(r) for r in results]
    print(f'{sum(ok)}/{len(ok)} dates match the CSV.')
    if all(ok):
        print('The live weather code reproduces the training weather. If you set the coordinates yourselves, you can now put HAVOAI_COORDS_CONFIRMED=1 in .env.')
    else:
        print('Some dates differ. If EVERY weather column differs a little, the coordinates probably are not the ones used for training.\nIf only one column differs, check how that column was built (units, aggregation). Send me this printout.')
    return all(ok)


if __name__ == '__main__':
    data = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'havoai_final_dataset_labeled.csv'), parse_dates=['date'])
    sys.exit(0 if report(replay(data, sys.argv[1:] or DEFAULT_DATES, models=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models'))) else 1)
