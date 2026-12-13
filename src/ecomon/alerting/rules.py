from collections import namedtuple

import numpy as np
import pandas as pd

Hit = namedtuple(
    "Hit", ["start", "end", "value", "threshold", "score", "baseline"], defaults=[None, None]
)


def infer_step(index):
    if len(index) < 2:
        return pd.Timedelta(0)
    return pd.Series(index).diff().median()


def runs(mask, max_gap):
    idx = mask.index[mask.to_numpy(dtype=bool)]
    if len(idx) == 0:
        return []
    ts = pd.Series(idx)
    group = (ts.diff() > max_gap).cumsum()
    return [(g.iloc[0], g.iloc[-1]) for _, g in ts.groupby(group)]


def threshold_hits(series, op, value, min_duration, step=None):
    s = series.dropna()
    if s.empty:
        return []
    if step is None:
        step = infer_step(s.index)
    mask = s > value if op == ">" else s < value
    hits = []
    # пропуск больше полутора шагов рвет эпизод, длительность считаем с учетом последнего шага
    for start, end in runs(mask, step * 1.5):
        if end - start + step < min_duration:
            continue
        segment = s[start:end]
        peak = segment.max() if op == ">" else segment.min()
        hits.append(Hit(start, end, float(peak), value))
    return hits


def mad(window):
    return np.median(np.abs(window - np.median(window)))


def robust_zscore(series, window, min_periods):
    # норма считается по прошлому окну без текущей точки, иначе выброс сам себя маскирует
    roll = series.rolling(window, min_periods=min_periods, closed="left")
    median = roll.median()
    spread = roll.apply(mad, raw=True).replace(0, np.nan)
    # 0.6745 приводит mad к масштабу стандартного отклонения для нормального распределения
    z = 0.6745 * (series - median) / spread
    return z, median


def z_mask(s, z, z_threshold, direction, min_value):
    if direction == "up":
        mask = z > z_threshold
    elif direction == "down":
        mask = z < -z_threshold
    else:
        mask = z.abs() > z_threshold
    if min_value is not None:
        mask = mask & (s >= min_value)
    return mask.fillna(False)


def z_episodes(s, z, median, mask, z_threshold, max_gap):
    hits = []
    for start, end in runs(mask, max_gap):
        peak = z[start:end][mask[start:end]].abs().idxmax()
        hits.append(
            Hit(start, end, float(s[peak]), z_threshold, float(z[peak]), float(median[peak]))
        )
    return hits


def robust_z_hits(series, window, z_threshold, direction, min_periods, step=None, min_value=None):
    s = series.dropna()
    if len(s) <= min_periods:
        return []
    z, median = robust_zscore(s, window, min_periods)
    mask = z_mask(s, z, z_threshold, direction, min_value)
    if step is None:
        step = infer_step(s.index)
    return z_episodes(s, z, median, mask, z_threshold, step * 1.5)


def past_same_days(years, doy, year, day, window_days):
    # те же дни года плюс минус окно, только в прошлые годы
    dist = np.abs(doy - day)
    dist = np.minimum(dist, 365 - dist)
    return (years < year) & (dist <= window_days)


def seasonal_zscore(series, window_days, min_years, log=False):
    """норма дня: те же дни года в прошлые годы, плюс минус window_days.

    одно окно по прошлому месяцу не годится для рядов с сезоном: обычное осеннее
    цветение в нем выглядит выбросом. текущий год в норму не входит.
    """
    x = np.log10(series) if log else series
    values = x.to_numpy()
    years = series.index.year.to_numpy()
    doy = series.index.day_of_year.to_numpy()
    z = np.full(len(series), np.nan)
    median = np.full(len(series), np.nan)
    for i in range(len(series)):
        past = past_same_days(years, doy, years[i], doy[i], window_days)
        if len(np.unique(years[past])) < min_years:
            continue
        base = values[past]
        median[i] = np.median(base)
        spread = mad(base)
        if spread > 0:
            z[i] = 0.6745 * (values[i] - median[i]) / spread
    # норму отдаем в исходных единицах, чтобы писать ее в сообщении
    norm = 10**median if log else median
    return pd.Series(z, index=series.index), pd.Series(norm, index=series.index)


def season_band(series, days, window_days, min_years, quantiles=(0.1, 0.9)):
    """коридор нормы для графика: медиана и квантили тех же дней прошлых лет."""
    values = series.to_numpy()
    years = series.index.year.to_numpy()
    doy = series.index.day_of_year.to_numpy()
    rows = []
    for day in days:
        past = past_same_days(years, doy, day.year, day.day_of_year, window_days)
        if len(np.unique(years[past])) < min_years:
            rows.append((np.nan, np.nan, np.nan))
            continue
        rows.append((np.median(values[past]), *np.quantile(values[past], quantiles)))
    return pd.DataFrame(rows, index=days, columns=["median", "low", "high"])


def seasonal_z_hits(
    series,
    window_days,
    min_years,
    z_threshold,
    direction="up",
    log=False,
    min_value=None,
    max_gap=None,
):
    s = series.dropna()
    if log:
        s = s[s > 0]
    if s.empty:
        return []
    z, median = seasonal_zscore(s, window_days, min_years, log)
    mask = z_mask(s, z, z_threshold, direction, min_value)
    # облачные дни выпадают из ряда, max_gap не дает им резать один эпизод на части
    if max_gap is None:
        max_gap = infer_step(s.index) * 1.5
    return z_episodes(s, z, median, mask, z_threshold, max_gap)


def stale_hit(last_ts, now, max_age):
    max_hours = max_age / pd.Timedelta("1h")
    if last_ts is None:
        return Hit(None, now, float("nan"), max_hours)
    age = now - last_ts
    if age <= max_age:
        return None
    return Hit(last_ts, now, age / pd.Timedelta("1h"), max_hours)


def detection_rate(detected, valid, end, baseline_days):
    # доля пригодных дней с регистрацией за окно до последней регистрации.
    # +0.5 и +1 не дают оценке стать ровно 0 или 1 на коротком окне
    window = valid[(valid.index > end - baseline_days) & (valid.index <= end)]
    days = int(window.sum())
    hits = int((detected[window.index] & window).sum())
    return (hits + 0.5) / (days + 1), days


def absence_trace(detected, valid, baseline_days, min_baseline_days):
    """по дням: сколько пригодных дней вид молчит и насколько это странно.

    если вид регистрировался в доле p пригодных дней, то n пригодных дней тишины подряд
    случайно выпадают с вероятностью (1 - p) ** n. это и есть p-значение правила.
    дни с дождем или ветром не считаются, дней без данных в ряду нет вовсе.
    """
    detected = detected.astype(bool).sort_index()
    valid = valid.reindex(detected.index).fillna(False).astype(bool)
    rows = []
    last, rate, silent = None, None, 0
    for day in detected.index:
        if detected[day]:
            last, silent = day, 0
            rate, days = detection_rate(detected, valid, day, baseline_days)
            if days < min_baseline_days:
                rate = None
        elif last is not None and rate is not None and valid[day]:
            silent += 1
        p_value = (1 - rate) ** silent if rate is not None and silent else np.nan
        rows.append((day, detected[day], valid[day], silent, rate, p_value, last))
    columns = ["day", "detected", "valid", "silent", "rate", "p_value", "last_seen"]
    return pd.DataFrame(rows, columns=columns).set_index("day")


def absence_hits(detected, valid, alpha, baseline_days, min_baseline_days):
    trace = absence_trace(detected, valid, baseline_days, min_baseline_days)
    trace = trace[trace["p_value"] < alpha]
    hits = []
    # один эпизод это одна тишина после одной последней регистрации
    for _, ep in trace.groupby("last_seen"):
        end = ep.iloc[-1]
        hits.append(
            Hit(ep.index[0], ep.index[-1], float(end["silent"]), alpha, end["p_value"], end["rate"])
        )
    return hits
