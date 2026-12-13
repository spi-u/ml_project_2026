"""подбор порогов правила цвета воды на ряду хлорофилла 2003-2022.

для каждой пары порогов считает, сколько эпизодов правило дает в другие годы
и в какой день впервые срабатывает в окне replay из settings.yaml.
запуск: make evaluate-water. сеть не нужна, нужен data/sample/precomputed/chlorophyll.csv
результат: таблица на экране и data/sample/precomputed/water_rule_eval.csv
"""

import pandas as pd

from ecomon.alerting.rules import seasonal_z_hits
from ecomon.config import ROOT, load_config, load_rules

PRE = ROOT / "data" / "sample" / "precomputed"
Z_GRID = [3, 4, 5, 6]
SHARE_GRID = [0.1, 0.2, 0.3]
# без нижней границы правило ловит весенние всплески при хлорофилле около 1 мг/м3
MIN_VALUE_GRID = [0, 5]


def load_series(min_share):
    df = pd.read_csv(PRE / "chlorophyll.csv", parse_dates=["date"])
    df = df[df["confidence"] >= min_share]
    return pd.Series(df["value"].to_numpy(), index=df["date"].dt.tz_localize("UTC"))


def score(series, rule, z, min_value, replay):
    hits = seasonal_z_hits(
        series, rule["season_window"], rule["min_years"], z, "up", True, min_value, rule["max_gap"]
    )
    starts = pd.Series([h.start for h in hits], dtype="datetime64[ns, UTC]")
    lo = pd.Timestamp(replay["start"], tz="UTC")
    hi = pd.Timestamp(replay["end"], tz="UTC")
    # первые годы уходят на норму, сравнивать можно с года, где прошлых лет хватает
    first_year = series.index.year.min() + rule["min_years"]
    other = [y for y in range(first_year, series.index.year.max() + 1) if y != lo.year]
    in_other = starts[starts.dt.year.isin(other)]
    in_event = starts[(starts >= lo) & (starts <= hi)]
    first = in_event.min() if len(in_event) else None
    row = {
        "min_share": None,
        "z": z,
        "min_value": min_value,
        "episodes_per_year": round(len(in_other) / len(other), 2),
        "years_with_alarm": in_other.dt.year.nunique(),
        "years": len(other),
        "first_alert": first.date() if first is not None else None,
    }
    for day in replay["events"]:
        lead = (pd.Timestamp(day, tz="UTC") - first).days if first is not None else None
        row[f"lead_{day}"] = lead
    return row


def main():
    cfg = load_config()
    rule = next(r for r in load_rules(cfg) if r["kind"] == "seasonal_zscore")
    rows = []
    for share in SHARE_GRID:
        series = load_series(share)
        for z in Z_GRID:
            for floor in MIN_VALUE_GRID:
                row = score(series, rule, z, floor, cfg["replay"])
                rows.append({**row, "min_share": share})
    table = pd.DataFrame(rows)
    table.to_csv(PRE / "water_rule_eval.csv", index=False)
    window, years = rule["season_window"], rule["min_years"]
    print(f"окно нормы плюс минус {window} дн., прошлых лет не меньше {years}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
