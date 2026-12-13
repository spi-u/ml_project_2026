import logging
from collections import Counter
from datetime import UTC, datetime, time

import httpx
import pandas as pd

from ecomon.alerting.engine import evaluate
from ecomon.alerting.manager import compose, plan, status_changes
from ecomon.alerting.notifiers import NotifyError
from ecomon.config import resolve
from ecomon.connectors.base import load_sample, sample_path, save_sample
from ecomon.connectors.openmeteo import OpenMeteoAir, OpenMeteoWeather
from ecomon.connectors.precomputed import BirdnetRecorder, LandsatThermal, ModisChlorophyll
from ecomon.storage import Storage

log = logging.getLogger(__name__)

CONNECTORS = {
    "open_meteo_weather": OpenMeteoWeather,
    "open_meteo_air": OpenMeteoAir,
    "birdnet_recorder": BirdnetRecorder,
    "modis_chlorophyll": ModisChlorophyll,
    "landsat_thermal": LandsatThermal,
}


def day_bounds(start, end, now):
    lo = pd.Timestamp(datetime.combine(start, time.min), tz="UTC")
    hi = pd.Timestamp(datetime.combine(end, time.max), tz="UTC")
    return lo, min(hi, pd.Timestamp(now))


def ingest(cfg, storage, start, end, offline, save=False, now=None):
    now = now or datetime.now(UTC)
    lo, hi = day_bounds(start, end, now)
    sample_dir = resolve(cfg["sample_dir"])
    total = 0
    with httpx.Client(timeout=30) as client:
        for src in cfg["sources"]:
            connector = CONNECTORS[src["connector"]](src["id"], src["variables"], client)
            for site_id in src["sites"]:
                path = sample_path(sample_dir, src["id"], site_id)
                archive = getattr(connector, "precomputed", False)
                if archive:
                    raw = connector.read(sample_dir)
                elif offline:
                    raw = load_sample(path)
                else:
                    site = cfg["site_by_id"][site_id]
                    raw = connector.fetch_raw(site["lat"], site["lon"], start, end)
                    if save:
                        save_sample(path, raw)
                df = connector.parse(raw, site_id)
                # прогнозные часы из будущего не считаем наблюдениями. заранее посчитанный
                # ряд берем с самого начала: сезонной норме нужны прошлые годы
                df = df[df["ts"] <= hi] if archive else df[(df["ts"] >= lo) & (df["ts"] <= hi)]
                n = storage.upsert_observations(df)
                log.info("%s/%s: %d наблюдений", src["id"], site_id, n)
                total += n
    return total


def analyze(cfg, rules, storage, now):
    alerts = evaluate(rules, storage, cfg, now)
    new = storage.upsert_alerts(alerts)
    return len(alerts), len(new)


def notify(storage, notifier, rules, now, limit=None):
    """один запуск менеджера: статусы, решения по новым оповещениям, отправка."""
    rules_by_id = {r["id"]: r for r in rules}
    for alert_id, status in status_changes(storage.alert_records(), rules_by_id, now):
        storage.set_status(alert_id, status)
    active = [a for a in storage.alert_records() if a["status"] == "firing"]
    decisions = plan(storage.pending_alerts(), active, storage.last_sent(), rules_by_id, now)
    counts = Counter()
    for d in decisions:
        if d["delivery"] != "send":
            storage.set_delivery(d["alert_id"], d["delivery"], d["severity"], d["message"], None)
            counts[d["delivery"]] += 1
    for text, batch, delivery in compose(decisions, now):
        if limit is not None and counts["messages"] >= limit:
            break
        try:
            notifier.send_text(text)
        except NotifyError as exc:
            # неотправленные остаются в очереди до следующего запуска
            log.error("сообщение не отправлено: %s", exc)
            break
        for d in batch:
            storage.set_delivery(d["alert_id"], delivery, d["severity"], d["message"], now)
        counts["messages"] += 1
        counts[delivery] += len(batch)
    return counts


class Snapshot:
    """база в памяти для прогона по дням. правило видит только точки до часов демо,
    это обеспечивает end, который движок передает в каждый запрос."""

    def __init__(self, storage):
        self.storage = storage
        self.frames = {}

    def load_observations(self, site_id=None, source=None, variable=None, end=None):
        key = (site_id, source, variable)
        if key not in self.frames:
            self.frames[key] = self.storage.load_observations(site_id, source, variable)
        df = self.frames[key]
        return df if end is None else df[df["ts"] <= end]

    def last_timestamps(self, end=None):
        return self.storage.last_timestamps(end)


def day_end(day):
    return datetime.combine(day, time(23, 59), tzinfo=UTC)


def replay(cfg, rules, storage, notifier, limit):
    """часы демо идут по дням, как ежедневный запуск по расписанию."""
    cache = {}
    totals = Counter()
    snapshot = Snapshot(storage)
    for now in pd.date_range(day_end(cfg["demo"]["start"]), day_end(cfg["demo"]["end"]), freq="1D"):
        storage.upsert_alerts(evaluate(rules, snapshot, cfg, now, cache))
        left = None if limit is None else max(limit - totals["messages"], 0)
        totals.update(notify(storage, notifier, rules, now, left))
    return totals


def run_demo(cfg, rules, notifier, offline, limit=None):
    db_path = resolve(cfg["demo"]["db_path"])
    db_path.unlink(missing_ok=True)
    start, end = cfg["demo"]["start"], cfg["demo"]["end"]
    with Storage(db_path) as storage:
        # весь срез грузим сразу, правила все равно видят только точки до часов демо
        n_obs = ingest(cfg, storage, start, end, offline=offline, now=day_end(end))
        totals = replay(cfg, rules, storage, notifier, limit)
        n_alerts = len(storage.alert_records())
    keys = ["messages", "sent", "digest", "cooldown", "archive", "journal"]
    return {"observations": n_obs, "alerts": n_alerts, **{k: totals[k] for k in keys}}
