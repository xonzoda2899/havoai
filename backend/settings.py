"""Settings read from the .env file (copy .env.example to .env). Nothing secret is stored in the code."""
import os
from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, '.env'))             # does nothing if there is no .env file


class SettingsError(Exception):
    pass


def load_settings(env=None):
    """Read and check the settings. `env` is only passed in by the tests."""
    env = os.environ if env is None else env

    def number(name, default, low, high):
        raw = str(env.get(name, default)).strip()
        try:
            value = float(raw)
        except ValueError:
            raise SettingsError(f'{name} in .env must be a number, but it is "{raw}".')
        if not (low <= value <= high):
            raise SettingsError(f'{name} in .env must be between {low} and {high}, but it is {value}.')
        return value

    return {
        'lat': number('HAVOAI_LAT', 41.31, -90, 90),
        'lon': number('HAVOAI_LON', 69.28, -180, 180),
        'tz': str(env.get('HAVOAI_TZ', 'Asia/Tashkent')).strip() or 'Asia/Tashkent',
        # The training script's coordinates are unknown, so 41.31, 69.28 is an ASSUMPTION.
        # Set HAVOAI_COORDS_CONFIRMED=1 once the replay check shows the weather matches the CSV.
        'coords_are_assumption': str(env.get('HAVOAI_COORDS_CONFIRMED', '0')).strip() != '1',
        # AQICN (WAQI) token and station. The station number 11219 = "Tashkent US Embassy" (confirmed in a real feed answer).
        'waqi_token': str(env.get('WAQI_TOKEN', '')).strip(),
        'waqi_station': str(env.get('WAQI_STATION', '@11219')).strip() or '@11219',
    }


SETTINGS = load_settings()
