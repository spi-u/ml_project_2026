import warnings

import numpy as np
import pandas as pd

from ecomon.alerting.rules import past_same_days
from ecomon.config import ROOT

CACHE = ROOT / "data" / "cache" / "thermal"
# шаг сетки в метрах: тепловой канал landsat 8 снят с шагом 100 м, landsat 7 с шагом 60 м
RESOLUTION = 90
WINTER = [12, 1, 2, 3]
MIN_NEIGHBORS = 2

# пересчет канала st из документации usgs landsat collection 2 level 2
SCALE, OFFSET = 0.00341802, 149.0
# биты qa_pixel: 0 пусто, 1 расширенное облако, 2 перистые, 3 облако, 4 тень облака.
# снег не маскируем: зимой термальные поля видно как раз как проталины
CLOUD_BITS = 0b11111


def surface_temp(lwir, qa):
    """температура поверхности в градусах цельсия, облака и пустые пиксели nan."""
    temp = lwir.astype("float32") * SCALE + OFFSET - 273.15
    bad = (lwir == 0) | ((qa & CLOUD_BITS) > 0)
    return np.where(bad, np.float32(np.nan), temp)


def clear_share(temp):
    return np.isfinite(temp).mean(axis=(1, 2))


def relative_temp(temp):
    # погода и время года сдвигают всю сцену разом, поэтому сравниваем пиксель с медианой окна
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return temp - np.nanmedian(temp, axis=(1, 2), keepdims=True)


def pixel_zscore(rel, dates, window_days, min_years, mad_floor):
    """z каждого пикселя против его нормы: те же недели прошлых лет, медиана и mad.

    mad_floor не дает z взлететь там, где пиксель из года в год почти одинаковый,
    это порядок погрешности самого продукта st.
    """
    years = dates.year.to_numpy()
    doy = dates.day_of_year.to_numpy()
    z = np.full(rel.shape, np.nan, dtype="float32")
    for i in range(len(rel)):
        past = past_same_days(years, doy, years[i], doy[i], window_days)
        if len(np.unique(years[past])) < min_years:
            continue
        base = rel[past]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(base, axis=0)
            spread = np.nanmedian(np.abs(base - median), axis=0)
        # пиксель, который в прошлые годы почти всегда был под облаками, нормы не имеет
        enough = np.isfinite(base).sum(axis=0) >= min_years
        zi = 0.6745 * (rel[i] - median) / np.maximum(spread, mad_floor)
        z[i] = np.where(enough, zi, np.nan)
    return z


def confirmed_change(z, days, z_threshold, max_days):
    """пиксель изменился, если z по модулю за порогом и сейчас, и в прошлом ясном снимке.

    один снимок обманывает часто: край облака, дымка, свежий снег. знак должен совпасть,
    а прошлый снимок должен быть не старше max_days.
    """
    out = np.zeros(z.shape, dtype=bool)
    last_z = np.full(z.shape[1:], np.nan)
    last_day = np.full(z.shape[1:], np.nan)
    for i in range(len(z)):
        hit = np.abs(z[i]) > z_threshold
        recent = (days[i] - last_day) <= max_days
        same = np.sign(last_z) == np.sign(z[i])
        out[i] = hit & recent & same & (np.abs(last_z) > z_threshold)
        seen = np.isfinite(z[i])
        last_z = np.where(seen, z[i], last_z)
        last_day = np.where(seen, days[i], last_day)
    return out


def changed_area(mask, resolution):
    hectares = resolution * resolution / 10_000
    return mask.sum(axis=(1, 2)) * hectares


def winter_norm(rel_winter):
    """насколько пиксель в снежный сезон обычно теплее окрестности, медиана по зимам.

    зимой термальные поля и теплая река без снега, поэтому долину видно как теплую линию.
    на плато края облаков и метели дают ложные изменения, площадь считаем только в долине.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(rel_winter, axis=0)


def drop_isolated(mask, min_neighbors):
    # у настоящего изменения соседние пиксели тоже изменились, одиночный пиксель
    # чаще всего край облака, который маска qa_pixel пропустила
    h, w = mask.shape[1:]
    padded = np.pad(mask, [(0, 0), (1, 1), (1, 1)])
    neighbors = sum(
        padded[:, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w].astype("int8")
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if (dy, dx) != (0, 0)
    )
    return mask & (neighbors >= min_neighbors)


def drop_noisy_scenes(z, mask, z_threshold, max_share):
    """снимок, где за порогом разом больше max_share долины, считаем испорченным, как облачный.

    так выглядят поздний снег на плато в июне и дымка, которую маска облаков не видит.
    новое тепло занимает малую часть долины.
    """
    valley = z[:, mask]
    seen = np.maximum(np.isfinite(valley).sum(axis=1), 1)
    noisy = (np.abs(valley) > z_threshold).sum(axis=1) / seen > max_share
    return np.where(noisy[:, None, None], np.nan, z), noisy


def changed_mask(z, days, mask, src):
    """пиксели долины, где тепло отклонилось от нормы в двух ясных снимках подряд."""
    z, noisy = drop_noisy_scenes(z, mask, src["pixel_z"], src["max_noisy_share"])
    changed = confirmed_change(z, days, src["pixel_z"], src["max_days"]) & mask
    return drop_isolated(changed, MIN_NEIGHBORS), noisy


def used_scenes(z, mask, noisy):
    # в ряд идут снимки, где у долины уже есть норма и снимок не отброшен как испорченный
    return np.isfinite(z[:, mask]).any(axis=1) & ~noisy


def read_stack(paths):
    """склеить годы из кэша: даты, температура с маской облаков, координаты сетки."""
    parts = [np.load(p) for p in paths]
    dates = np.concatenate([p["time"] for p in parts])
    temp = np.concatenate([surface_temp(p["lwir"], p["qa"]) for p in parts])
    return dates, temp, parts[0]["x"], parts[0]["y"]


def prepare(paths, src):
    """снимки, где окно ясное хотя бы на min_share, их относительная температура и долина."""
    dates, temp, x, y = read_stack(paths)
    share = clear_share(temp)
    keep = share >= src["min_share"]
    dates = pd.DatetimeIndex(dates[keep])
    rel = relative_temp(temp[keep])
    # маска по зимам до valley_until, чтобы события после нее не влияли на саму маску
    winter = dates.month.isin(WINTER) & (dates < pd.Timestamp(src["valley_until"]))
    norm = winter_norm(rel[winter])
    return {
        "dates": dates,
        "days": (dates - dates[0]).days.to_numpy(),
        "rel": rel,
        "share": share[keep],
        "winter": norm,
        "mask": norm >= src["valley_excess"],
        "x": x,
        "y": y,
    }
