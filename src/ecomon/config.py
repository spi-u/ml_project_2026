import os
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

from ecomon.schema import SEVERITIES

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"

CONNECTOR_NAMES = [
    "open_meteo_weather",
    "open_meteo_air",
    "birdnet_recorder",
    "modis_chlorophyll",
    "landsat_thermal",
]

RULE_FIELDS = {
    "threshold": ["variable", "op", "value"],
    "robust_zscore": ["variable"],
    "seasonal_zscore": ["variable"],
    "source_stale": ["max_age"],
    "absence": ["variables", "alpha"],
}
RULE_DEFAULTS = {
    "sites": None,
    "resample": None,
    "agg": "mean",
    "min_duration": "0h",
    "window": "30D",
    "z": 4.0,
    "direction": "both",
    "min_periods": 10,
    "min_value": None,
    "baseline": "21D",
    "min_baseline_days": 7,
    "weather_source": None,
    "max_precipitation": None,
    "max_wind": None,
    "season_window": 7,
    "min_years": 5,
    "log": False,
    "min_confidence": None,
    "max_gap": None,
    "action": None,
    "resolve_after": "2D",
    "repeat_interval": "3D",
}
CHOICES = {
    "op": [">", "<"],
    "agg": ["mean", "max", "min", "sum"],
    "direction": ["up", "down", "both"],
    "severity": SEVERITIES,
}
INTERVALS = [
    "resample",
    "min_duration",
    "window",
    "max_age",
    "baseline",
    "max_gap",
    "resolve_after",
    "repeat_interval",
]


class ConfigError(Exception):
    pass


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_yaml(path):
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"нет файла {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: ожидался словарь верхнего уровня")
    return data


def require(data, keys, where):
    missing = [k for k in keys if k not in data]
    if missing:
        raise ConfigError(f"{where}: нет полей {missing}")


def load_config(path=CONFIG_DIR / "settings.yaml"):
    cfg = read_yaml(path)
    require(cfg, ["db_path", "sample_dir", "demo", "sites", "sources"], path)
    require(cfg["demo"], ["start", "end", "db_path"], "demo")
    if cfg["demo"]["end"] < cfg["demo"]["start"]:
        raise ConfigError("demo.end раньше demo.start")

    for site in cfg["sites"]:
        require(site, ["id", "name", "lat", "lon"], "sites")
        if not (-90 <= site["lat"] <= 90 and -180 <= site["lon"] <= 180):
            raise ConfigError(f"точка {site['id']}: координаты вне диапазона")
    cfg["site_by_id"] = {s["id"]: s for s in cfg["sites"]}

    for src in cfg["sources"]:
        require(src, ["id", "connector", "sites", "variables"], "sources")
        if src["connector"] not in CONNECTOR_NAMES:
            raise ConfigError(f"источник {src['id']}: неизвестный коннектор {src['connector']}")
        unknown = set(src["sites"]) - set(cfg["site_by_id"])
        if unknown:
            raise ConfigError(f"источник {src['id']}: неизвестные точки {sorted(unknown)}")
    cfg["source_by_id"] = {s["id"]: s for s in cfg["sources"]}
    cfg["names"] = cfg.get("names") or {}
    if "replay" in cfg:
        require(cfg["replay"], ["site", "start", "end", "events", "maps"], "replay")
        if cfg["replay"]["site"] not in cfg["site_by_id"]:
            raise ConfigError(f"replay: неизвестная точка {cfg['replay']['site']}")
    return cfg


def check_rule(raw, source_ids):
    require(raw, ["id", "kind", "source", "severity", "title"], "правило")
    where = f"правило {raw['id']}"
    if raw["kind"] not in RULE_FIELDS:
        raise ConfigError(f"{where}: неизвестный тип {raw['kind']}")
    require(raw, RULE_FIELDS[raw["kind"]], where)
    if raw["source"] not in source_ids:
        raise ConfigError(f"{where}: неизвестный источник {raw['source']}")

    rule = {**RULE_DEFAULTS, **raw}
    for key, allowed in CHOICES.items():
        if key in rule and rule[key] not in allowed:
            raise ConfigError(f"{where}: {key} должно быть одним из {allowed}")
    for key in INTERVALS:
        if rule.get(key) is None:
            continue
        try:
            rule[key] = pd.Timedelta(rule[key])
        except ValueError:
            raise ConfigError(f"{where}: {key} не похоже на интервал") from None
    if rule["z"] <= 0 or rule["min_periods"] < 3:
        raise ConfigError(f"{where}: нужно z > 0 и min_periods >= 3")
    if rule["min_years"] < 2 or not 1 <= rule["season_window"] <= 60:
        raise ConfigError(f"{where}: нужно min_years >= 2 и season_window от 1 до 60 дней")
    if rule["min_confidence"] is not None:
        check_share(rule["min_confidence"], f"{where}: min_confidence")
    if rule["kind"] == "absence" and not 0 < rule["alpha"] < 1:
        raise ConfigError(f"{where}: alpha должно быть между 0 и 1")
    if rule["weather_source"] is not None and rule["weather_source"] not in source_ids:
        raise ConfigError(f"{where}: неизвестный источник погоды {rule['weather_source']}")
    return rule


def load_rules(cfg, path=CONFIG_DIR / "rules.yaml"):
    data = read_yaml(path)
    rules = [check_rule(r, cfg["source_by_id"]) for r in data.get("rules", [])]
    ids = [r["id"] for r in rules]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ConfigError(f"повторяются id правил: {dupes}")
    return rules


def telegram_credentials():
    load_dotenv(ROOT / ".env")
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        raise ConfigError("не заданы TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID, см. .env.example")
    return token, chat_id


def check_share(value, where):
    if not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ConfigError(f"{where}: нужно число от 0 до 1")


def load_models_config(path=CONFIG_DIR / "models.yaml"):
    data = read_yaml(path)
    require(data, ["birdnet", "speciesnet"], path)
    bird = data["birdnet"]
    require(bird, ["species", "others", "target_precision", "site"], "birdnet")
    for sp in bird["species"]:
        require(sp, ["code", "label", "threshold"], "birdnet.species")
        check_share(sp["threshold"], f"порог {sp['code']}")
    codes = [sp["code"] for sp in bird["species"]]
    if len(set(codes)) != len(codes):
        raise ConfigError("birdnet: повторяются коды видов")
    bird["species_by_code"] = {sp["code"]: sp for sp in bird["species"]}
    cam = data["speciesnet"]
    require(cam, ["detector_threshold", "accept_score", "seconds_per_frame"], "speciesnet")
    check_share(cam["detector_threshold"], "speciesnet.detector_threshold")
    check_share(cam["accept_score"], "speciesnet.accept_score")
    return data
