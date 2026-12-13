from datetime import date, timedelta

import pandas as pd

from ecomon.connectors.base import ConnectorError, get_json

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

ARCHIVE_DELAY_DAYS = 7
UNITS = {"μg/m³": "мкг/м3", "mm": "мм", "km/h": "км/ч"}


def parse_hourly(raw, site_id, source_id, variables):
    hourly = raw.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ConnectorError(f"{source_id}/{site_id}: в ответе нет hourly.time")
    units = raw.get("hourly_units", {})
    ts = pd.to_datetime(hourly["time"]).tz_localize("UTC")
    frames = []
    for var in variables:
        if var not in hourly:
            raise ConnectorError(f"{source_id}/{site_id}: нет переменной {var}")
        frames.append(
            pd.DataFrame(
                {
                    "ts": ts,
                    "site_id": site_id,
                    "source": source_id,
                    "variable": var,
                    "value": pd.to_numeric(pd.Series(hourly[var]), errors="coerce"),
                    "unit": UNITS.get(units.get(var, ""), units.get(var, "")),
                    "confidence": float("nan"),
                    "is_synthetic": False,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class OpenMeteo:
    def __init__(self, source_id, variables, client):
        self.source_id = source_id
        self.variables = variables
        self.client = client

    def url(self, end):
        raise NotImplementedError

    def fetch_raw(self, lat, lon, start, end):
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": ",".join(self.variables),
            "timezone": "UTC",
        }
        return get_json(self.client, self.url(end), params)

    def parse(self, raw, site_id):
        return parse_hourly(raw, site_id, self.source_id, self.variables)


class OpenMeteoWeather(OpenMeteo):
    def url(self, end):
        # архив era5 отстает на несколько дней, свежие сутки берем из прогнозного api
        if end > date.today() - timedelta(days=ARCHIVE_DELAY_DAYS):
            return FORECAST_URL
        return ARCHIVE_URL


class OpenMeteoAir(OpenMeteo):
    def url(self, end):
        return AIR_URL
