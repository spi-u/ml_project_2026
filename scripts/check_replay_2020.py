"""проверка, виден ли инцидент осени 2020 у халактырского пляжа в хлорофилле modis.

печатает медиану хлорофилла у побережья по дням для 2018, 2019 и 2020 годов.
запуск: uv run python scripts/check_replay_2020.py
"""

import io

import httpx
import pandas as pd

ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chla1day.csv"
LAT = (53.2, 52.5)
LON = (158.6, 159.1)
MIN_VALID = 0.1


def load_year(year, client):
    query = (
        f"chlorophyll[({year}-09-01):1:({year}-10-15)]"
        f"[({LAT[0]}):1:({LAT[1]})][({LON[0]}):1:({LON[1]})]"
    )
    resp = client.get(f"{ERDDAP}?{query}")
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), skiprows=[1], parse_dates=["time"])
    daily = df.groupby(df["time"].dt.date)["chlorophyll"].agg(["median", "count", "size"])
    daily["valid"] = daily["count"] / daily["size"]
    # день без облаков хотя бы на 10 процентах пикселей, иначе медиана случайна
    daily.loc[daily["valid"] < MIN_VALID, "median"] = None
    daily.index = pd.to_datetime(daily.index).strftime("%m-%d")
    return daily["median"].rename(year)


if __name__ == "__main__":
    with httpx.Client(timeout=300) as client:
        table = pd.concat([load_year(y, client) for y in [2018, 2019, 2020]], axis=1)
    norm = table[[2018, 2019]].stack().median()
    print(table.round(1).to_string())
    print(f"\nнорма 2018-2019 по всему окну: {norm:.1f} мг/м3")
    first = table[2020][table[2020] > 5 * norm]
    print(f"первый день 2020 года выше нормы в 5 раз: {first.index[0] if len(first) else 'нет'}")
