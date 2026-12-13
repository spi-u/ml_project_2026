"""температура поверхности landsat над долиной гейзеров за 1999-2026 и ряд для правила.

запуск: make thermal. нужен extra geo, ключ не нужен. первый раз нужна сеть и около
25 минут, сцены по годам кэшируются в data/cache/thermal, повторный запуск их не качает.
чтобы взять свежие снимки текущего года, удалите его файл из кэша.
результат: data/sample/precomputed/thermal.csv и thermal_maps.npz
"""

import numpy as np
import odc.stac
import pandas as pd
import planetary_computer
import pyproj
import pystac_client

from ecomon.config import ROOT, load_config
from ecomon.sat.thermal import (
    CACHE,
    RESOLUTION,
    changed_area,
    changed_mask,
    pixel_zscore,
    prepare,
    used_scenes,
)

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
YEARS = range(1999, 2027)
# сцена целиком может быть в облаках на 80 процентов, а окно над долиной ясным
MAX_CLOUD = 80
CRS = "EPSG:32657"
PRE = ROOT / "data" / "sample" / "precomputed"


def thermal_band(item):
    # у landsat 5 и 7 канал называется lwir, у 8 и 9 lwir11. landsat 7 после 2013 года
    # не берем: есть landsat 8 без полос, а орбита landsat 7 позже ушла на утро
    platform, year = item.properties["platform"], item.datetime.year
    if platform in ("landsat-8", "landsat-9"):
        return "lwir11"
    if platform in ("landsat-5", "landsat-7") and year <= 2013:
        return "lwir"
    return None


def load_group(items, band, bbox):
    ds = odc.stac.load(
        items,
        bands=[band, "qa_pixel"],
        bbox=bbox,
        crs=CRS,
        resolution=RESOLUTION,
        groupby="solar_day",
        chunks={},
        patch_url=planetary_computer.sign,
    ).compute()
    return ds.rename({band: "lwir"})


def fetch_year(catalog, year, bbox):
    path = CACHE / f"{year}.npz"
    if path.exists():
        return path
    items = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=str(year),
        query={"eo:cloud_cover": {"lt": MAX_CLOUD}},
    ).item_collection()
    groups = {}
    for item in items:
        band = thermal_band(item)
        if band:
            groups.setdefault(band, []).append(item)
    parts = [load_group(group, band, bbox) for band, group in groups.items()]
    if not parts:
        return None
    times = np.concatenate([p.time.to_numpy() for p in parts])
    lwir = np.concatenate([p.lwir.to_numpy() for p in parts])
    qa = np.concatenate([p.qa_pixel.to_numpy() for p in parts])
    order = np.argsort(times)
    CACHE.mkdir(parents=True, exist_ok=True)
    # пишем во временный файл: если загрузку прервать, недописанный год не примется за кэш
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        time=times[order].astype("datetime64[D]"),
        lwir=lwir[order],
        qa=qa[order],
        x=parts[0].x.to_numpy(),
        y=parts[0].y.to_numpy(),
    )
    tmp.replace(path)
    print(f"{year}: сцен {len(order)}", flush=True)
    return path


def download(box):
    south, north, west, east = box
    cached = all((CACHE / f"{year}.npz").exists() for year in YEARS)
    catalog = None if cached else pystac_client.Client.open(STAC)
    paths = [fetch_year(catalog, year, [west, south, east, north]) for year in YEARS]
    return [p for p in paths if p is not None]


def build_series(stack, z, changed, noisy, site_id):
    used = used_scenes(z, stack["mask"], noisy)
    return pd.DataFrame(
        {
            "date": stack["dates"][used].strftime("%Y-%m-%d"),
            "site_id": site_id,
            "variable": "changed_area",
            "value": changed_area(changed[used], RESOLUTION).round(2),
            "confidence": stack["share"][used].round(3),
            "is_synthetic": False,
        }
    )


def grid_lat_lon(x, y):
    # сетка в utm. для карты хватает широты по строкам и долготы по столбцам:
    # поворот сетки относительно меридиана сдвигает край окна меньше чем на пиксель
    to_wgs = pyproj.Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, _ = to_wgs.transform(x, np.full_like(x, y[len(y) // 2]))
    _, lat = to_wgs.transform(np.full_like(y, x[len(x) // 2]), y)
    return lat, lon


def save_maps(stack, z, noisy, map_days, path):
    dates = stack["dates"]
    picks = [int(np.abs(dates - pd.Timestamp(day)).argmin()) for day in map_days]
    lat, lon = grid_lat_lon(stack["x"], stack["y"])
    # z до фильтра испорченных снимков, чтобы было видно, почему снимок отброшен
    np.savez_compressed(
        path,
        lat=lat,
        lon=lon,
        mask=stack["mask"],
        winter=stack["winter"].astype("float32"),
        dates=dates[picks].to_numpy().astype("datetime64[D]"),
        z=z[picks].astype("float32"),
        noisy=noisy[picks],
    )


def main():
    cfg = load_config()
    src = cfg["source_by_id"]["thermal"]
    stack = prepare(download(src["box"]), src)
    z = pixel_zscore(
        stack["rel"], stack["dates"], src["season_window"], src["min_years"], src["mad_floor"]
    )
    changed, noisy = changed_mask(z, stack["days"], stack["mask"], src)
    series = build_series(stack, z, changed, noisy, src["sites"][0])
    series.to_csv(PRE / "thermal.csv", index=False)
    save_maps(stack, z, noisy, src["maps"], PRE / "thermal_maps.npz")
    print(
        f"снимков в ряду {len(series)}, отброшено испорченных {noisy.sum()}, "
        f"долина {stack['mask'].sum()} пикселей, наибольшая площадь {series['value'].max()} га"
    )


if __name__ == "__main__":
    main()
