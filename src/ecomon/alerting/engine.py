import logging

import pandas as pd

from ecomon.alerting.rules import (
    absence_hits,
    robust_z_hits,
    seasonal_z_hits,
    stale_hit,
    threshold_hits,
)
from ecomon.schema import make_alert_id, make_fingerprint

log = logging.getLogger(__name__)

DAY = pd.Timedelta("1D")


def prepare_series(obs, rule):
    if obs.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))
    if rule["min_confidence"] is not None:
        # у спутника confidence это доля моря без облаков, по нескольким пикселям медиана случайна
        obs = obs[obs["confidence"] >= rule["min_confidence"]]
    s = obs.set_index("ts")["value"].astype("float64").sort_index()
    s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
    if rule["resample"] is not None:
        r = s.resample(rule["resample"])
        # min_count=1 не дает превратить пустой интервал в ноль при суммировании
        s = r.sum(min_count=1) if rule["agg"] == "sum" else r.agg(rule["agg"])
    return s


def series_hits(rule, series):
    step = rule["resample"]
    if rule["kind"] == "threshold":
        return threshold_hits(series, rule["op"], rule["value"], rule["min_duration"], step)
    if rule["kind"] == "seasonal_zscore":
        return seasonal_z_hits(
            series,
            rule["season_window"],
            rule["min_years"],
            rule["z"],
            rule["direction"],
            rule["log"],
            rule["min_value"],
            rule["max_gap"],
        )
    return robust_z_hits(
        series,
        rule["window"],
        rule["z"],
        rule["direction"],
        rule["min_periods"],
        step,
        rule["min_value"],
    )


OPS = {">": "больше", "<": "меньше"}


def period(hit, rule):
    daily = rule["kind"] in ("absence", "seasonal_zscore") or (
        rule["resample"] is not None and rule["resample"] >= DAY
    )
    fmt = "%d.%m.%Y" if daily else "%d.%m.%Y %H:%M UTC"
    first, last = hit.start.strftime(fmt), hit.end.strftime(fmt)
    return first if first == last else f"с {first} по {last}"


def describe(rule, hit, site_name, unit):
    """текст оповещения: первая строка заголовок, дальше строки вида "поле: значение"."""
    lines = [rule["title"], f"Точка: {site_name}"]
    kind = rule["kind"]
    if kind == "absence":
        # оповещение есть только при p ниже порога, поэтому пишем порог как шанс 1 из n
        odds = f"{round(1 / hit.threshold):,}".replace(",", " ")
        lines += [
            f"Вид: {unit}",
            f"Не слышен: {hit.value:.0f} дн. подряд при пригодной погоде",
            f"Обычно слышен: в {hit.baseline * 100:.0f} процентах дней",
            f"Вероятность случайной тишины: меньше 1 из {odds}",
        ]
    elif kind == "threshold":
        lines += [
            f"Значение: {hit.value:.1f} {unit}",
            f"Порог: {OPS[rule['op']]} {rule['value']:g} {unit}",
        ]
    elif kind == "seasonal_zscore":
        ratio = hit.value / hit.baseline
        times = f"в {ratio:.0f} раз выше" if ratio >= 1 else f"в {1 / ratio:.0f} раз ниже"
        lines += [
            f"Значение: {hit.value:.1f} {unit}, {times} нормы",
            f"Норма этих недель: {hit.baseline:.1f} {unit}",
            f"Отклонение: z = {hit.score:.1f}, порог {rule['z']:g}",
        ]
    elif kind == "robust_zscore":
        lines += [
            f"Значение: {hit.value:.1f} {unit}",
            f"Норма за прошлый месяц: {hit.baseline:.1f} {unit}",
            f"Отклонение: z = {hit.score:.1f}, порог {rule['z']:g}",
        ]
    elif pd.isna(hit.value):
        lines.append("Данных нет совсем")
    else:
        lines.append(f"Нет новых данных: {hit.value:.0f} ч, допустимо {hit.threshold:g} ч")
    if kind != "source_stale":
        lines.append(f"Период: {period(hit, rule)}")
    if rule["action"]:
        lines.append(f"Что сделать: {rule['action']}")
    return "\n".join(lines)


def make_alert(rule, hit, site_id, subject, message, now):
    return {
        "alert_id": make_alert_id(rule["id"], site_id, subject, hit.start),
        "fingerprint": make_fingerprint(rule["id"], site_id, subject),
        "rule_id": rule["id"],
        "kind": rule["kind"],
        "source": rule["source"],
        "site_id": site_id,
        "subject": subject,
        "severity": rule["severity"],
        "status": "firing",
        "start_ts": hit.start,
        "end_ts": hit.end,
        "value": None if pd.isna(hit.value) else hit.value,
        "threshold": hit.threshold,
        "score": hit.score,
        "message": message,
        "created_at": now,
        "notified_at": None,
        "delivery": None,
    }


def rule_sites(rule, cfg):
    allowed = cfg["source_by_id"][rule["source"]]["sites"]
    return [s for s in allowed if rule["sites"] is None or s in rule["sites"]]


def cached_hits(rule, obs, site_id, cache):
    # при прогоне по дням архив спутника не меняется, считать его каждый день незачем
    if cache is None:
        return series_hits(rule, prepare_series(obs, rule))
    key = (rule["id"], site_id, len(obs), obs["ts"].max() if len(obs) else None)
    if key not in cache:
        cache[key] = series_hits(rule, prepare_series(obs, rule))
    return cache[key]


def evaluate_series_rule(rule, storage, cfg, now, cache=None):
    alerts = []
    for site_id in rule_sites(rule, cfg):
        obs = storage.load_observations(
            site_id=site_id, source=rule["source"], variable=rule["variable"], end=now
        )
        unit = obs["unit"].iloc[0] if not obs.empty else ""
        site_name = cfg["site_by_id"][site_id]["name"]
        for hit in cached_hits(rule, obs, site_id, cache):
            msg = describe(rule, hit, site_name, unit)
            alerts.append(make_alert(rule, hit, site_id, rule["variable"], msg, now))
    return alerts


def evaluate_stale_rule(rule, storage, cfg, now):
    # до установки датчика его молчание не поломка
    deployed = cfg["source_by_id"][rule["source"]].get("deployed")
    if deployed is not None and pd.Timestamp(now).date() < deployed:
        return []
    last = storage.last_timestamps(end=now)
    last = last[last["source"] == rule["source"]].set_index("site_id")["last_ts"]
    alerts = []
    for site_id in rule_sites(rule, cfg):
        last_ts = pd.Timestamp(last[site_id]) if site_id in last.index else None
        hit = stale_hit(last_ts, pd.Timestamp(now), rule["max_age"])
        if hit is None:
            continue
        msg = describe(rule, hit, cfg["site_by_id"][site_id]["name"], "")
        alerts.append(make_alert(rule, hit, site_id, rule["source"], msg, now))
    return alerts


def daily_weather(storage, rule, site_id, now):
    if rule["weather_source"] is None:
        return None
    obs = storage.load_observations(site_id=site_id, source=rule["weather_source"], end=now)
    if obs.empty:
        return None
    obs = obs.set_index("ts")
    rain = obs[obs["variable"] == "precipitation"]["value"].resample("1D").sum(min_count=1)
    wind = obs[obs["variable"] == "wind_speed_10m"]["value"].resample("1D").mean()
    ok = pd.Series(True, index=rain.index.union(wind.index))
    if rule["max_precipitation"] is not None:
        ok &= rain.reindex(ok.index) <= rule["max_precipitation"]
    if rule["max_wind"] is not None:
        ok &= wind.reindex(ok.index) <= rule["max_wind"]
    return ok


def species_days(storage, rule, site_id, variable, weather_ok, now):
    """дни с видом и пригодные для прослушивания дни, по одной точке на сутки."""
    obs = storage.load_observations(
        site_id=site_id, source=rule["source"], variable=variable, end=now
    )
    if obs.empty:
        return None, None, obs
    days = obs.set_index("ts")["value"].astype("float64")
    days.index = pd.DatetimeIndex(days.index).tz_convert("UTC").floor("1D")
    detected = days.groupby(level=0).max() > 0
    # нет погоды за день, значит не знаем, можно ли было услышать вид, такой день не считаем
    valid = (
        pd.Series(True, index=detected.index)
        if weather_ok is None
        else weather_ok.reindex(detected.index).fillna(False).astype(bool)
    )
    return detected, valid, obs


def evaluate_absence_rule(rule, storage, cfg, now):
    alerts = []
    for site_id in rule_sites(rule, cfg):
        weather_ok = daily_weather(storage, rule, site_id, now)
        site_name = cfg["site_by_id"][site_id]["name"]
        for variable in rule["variables"]:
            detected, valid, obs = species_days(storage, rule, site_id, variable, weather_ok, now)
            if obs.empty:
                continue
            hits = absence_hits(
                detected, valid, rule["alpha"], rule["baseline"], rule["min_baseline_days"]
            )
            name = cfg.get("names", {}).get(variable, variable)
            for hit in hits:
                msg = describe(rule, hit, site_name, name)
                if obs["is_synthetic"].any():
                    msg += "\nДанные: синтетические, демо"
                alerts.append(make_alert(rule, hit, site_id, variable, msg, now))
    return alerts


def evaluate(rules, storage, cfg, now, cache=None):
    alerts = []
    for rule in rules:
        if rule["kind"] == "source_stale":
            found = evaluate_stale_rule(rule, storage, cfg, now)
        elif rule["kind"] == "absence":
            found = evaluate_absence_rule(rule, storage, cfg, now)
        else:
            found = evaluate_series_rule(rule, storage, cfg, now, cache)
        log.debug("правило %s: %d срабатываний", rule["id"], len(found))
        alerts.extend(found)
    return alerts
