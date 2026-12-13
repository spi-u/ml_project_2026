"""собрать ряд виртуального регистратора из заранее посчитанных оценок birdnet.

запуск: make recorder. сеть и модели не нужны, только data/sample
результат: data/sample/precomputed/recorder.csv
"""

import json

import pandas as pd

from ecomon.bio.recorder import arrival_dates, rainy_days, simulate
from ecomon.config import ROOT, load_models_config

PRE = ROOT / "data" / "sample" / "precomputed"


def weather_hourly(site_id):
    raw = json.loads((ROOT / "data" / "sample" / "weather" / f"{site_id}.json").read_text())
    df = pd.DataFrame(raw["hourly"])
    return df.set_index(pd.to_datetime(df.pop("time")))


def main():
    mcfg = load_models_config()
    bird, rcfg = mcfg["birdnet"], mcfg["recorder"]
    clips = pd.read_csv(PRE / "birdnet_clips.csv")
    geo = pd.read_csv(PRE / "birdnet_geo.csv")
    labels = {sp["code"]: sp["label"] for sp in bird["species"]}
    thresholds = {sp["code"]: sp["threshold"] for sp in bird["species"]}
    year = pd.Timestamp(rcfg["start"]).year
    arrivals = arrival_dates(geo, labels, year, rcfg["geo_min_conf"])
    rainy = rainy_days(weather_hourly(rcfg["site"]), rcfg["rain_mm"])
    table = simulate(clips, thresholds, arrivals, rainy, rcfg, rcfg["site"])
    table.to_csv(PRE / "recorder.csv", index=False)
    print({c: str(d.date()) if d is not None else None for c, d in arrivals.items()})
    days = table[table["variable"] == "recorder_clips"]
    print(f"дней с записью {len(days)}, строк {len(table)}")


if __name__ == "__main__":
    main()
