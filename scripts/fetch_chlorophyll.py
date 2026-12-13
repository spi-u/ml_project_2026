"""скачать хлорофилл modis aqua у халактырского пляжа за 2003-2022 и собрать дневной ряд.

запуск: make chlorophyll. нужна сеть, около 60 мб, ключ не нужен.
сырые csv по годам кэшируются в data/cache/chlorophyll, повторный запуск их не качает.
результат: data/sample/precomputed/chlorophyll.csv и chlorophyll_maps.csv
"""

import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd

from ecomon.config import ROOT, load_config
from ecomon.sat.chlorophyll import ERDDAP, daily_series, erddap_query, read_pixels

CACHE = ROOT / "data" / "cache" / "chlorophyll"
PRE = ROOT / "data" / "sample" / "precomputed"
YEARS = range(2003, 2023)
HEADERS = {"User-Agent": "eco-monitor/0.1 (student project)"}


def fetch_year(client, year, box):
    path = CACHE / f"{year}.csv"
    if path.exists():
        return path.read_text()
    print(f"{year}: качаю", flush=True)
    for attempt in range(3):
        try:
            resp = client.get(f"{ERDDAP}?{erddap_query(year, box)}")
            resp.raise_for_status()
            break
        except httpx.HTTPError as exc:
            print(f"{year}: {type(exc).__name__}, повтор")
            time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit(f"{year}: erddap не ответил")
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(resp.text)
    return resp.text


def main():
    cfg = load_config()
    src = cfg["source_by_id"]["water"]
    site_id = src["sites"][0]
    # erddap читает по файлу на день, год идет около 2 минут, поэтому 4 года параллельно
    with httpx.Client(timeout=900, headers=HEADERS) as client, ThreadPoolExecutor(4) as pool:
        texts = pool.map(lambda y: fetch_year(client, y, src["box"]), YEARS)
        pixels = pd.concat([read_pixels(t) for t in texts])
    daily = daily_series(pixels)
    out = pd.DataFrame(
        {
            "date": daily["date"].dt.date,
            "site_id": site_id,
            "variable": "chlorophyll",
            "value": daily["median"].round(3),
            "confidence": daily["share"].round(3),
            "is_synthetic": False,
        }
    )
    out.to_csv(PRE / "chlorophyll.csv", index=False)
    # карты для веб-панели: дни из раздела replay в settings.yaml, облака и суша остаются пустыми
    map_days = pd.to_datetime(list(cfg["replay"]["maps"]))
    maps = pixels[pixels["time"].isin(map_days)]
    maps.round({"chlorophyll": 3}).to_csv(PRE / "chlorophyll_maps.csv", index=False)
    print(f"дней с данными {len(out)}, карт {maps['time'].nunique()}")


if __name__ == "__main__":
    main()
