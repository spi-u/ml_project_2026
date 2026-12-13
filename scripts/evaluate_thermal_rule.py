"""подбор порогов теплового правила по долине гейзеров.

1. реальный ряд 1999-2026: сколько эпизодов правило дает в год. известных тепловых
   событий в долине за это время нет, поэтому каждый эпизод считаем ложным.
2. оползни 3 июня 2007 и 4 января 2014: видит ли их правило.
3. чувствительность: в реальные снимки после случайной даты внедряем новое теплое
   пятно, как после выхода пара на новом участке, и смотрим, через сколько дней
   правило его заметит. даты берем в годы с нормой, без лет оползней.
   пятна синтетические, в demo они не попадают.

запуск: make evaluate-thermal. сеть не нужна, нужен кэш make thermal. около 3 минут.
результат: таблицы на экране, data/sample/precomputed/thermal_rule_eval.csv и thermal_power.csv
"""

import numpy as np
import pandas as pd

from ecomon.alerting.rules import threshold_hits
from ecomon.config import ROOT, load_config, load_rules
from ecomon.sat.thermal import (
    CACHE,
    RESOLUTION,
    changed_area,
    changed_mask,
    pixel_zscore,
    prepare,
    used_scenes,
)

PRE = ROOT / "data" / "sample" / "precomputed"
Z_GRID = [3, 4, 5]
AREA_GRID = [1, 3, 5, 10]
# 1 значит фильтр испорченных снимков выключен
NOISY_GRID = [1.0, 0.05]
# сторона пятна в пикселях 90 м: 2 это 3 га, 3 это 7 га, 5 это 20 га
SIZES = [2, 3, 5]
WARMING = [3, 6, 10, 15]
RUNS = 60
WAIT_DAYS = 120


def episode_starts(area, dates, min_area):
    hits = threshold_hits(pd.Series(area, index=dates), ">", min_area, pd.Timedelta(0))
    return pd.DatetimeIndex([h.start for h in hits], dtype="datetime64[ns]")


def real_row(z, days, dates, mask, src, years):
    changed, noisy = changed_mask(z, days, mask, src)
    # правило видит только снимки из thermal.csv, поэтому и эпизоды считаем по ним
    used = used_scenes(z, mask, noisy)
    area = changed_area(changed[used], RESOLUTION)
    starts = episode_starts(area, dates[used], src["min_area"])
    other = starts[starts.year.isin(years)]
    row = {
        "z": src["pixel_z"],
        "min_area": src["min_area"],
        "max_noisy_share": src["max_noisy_share"],
        "dropped_scenes": int(noisy.sum()),
        "episodes_per_year": round(len(other) / len(years), 2),
        "years_with_alarm": other.year.nunique(),
        "years": len(years),
    }
    for day, name in src["events"].items():
        lo = pd.Timestamp(day)
        after = starts[(starts >= lo) & (starts <= lo + pd.Timedelta(days=365))]
        row[name] = (after.min() - lo).days if len(after) else None
    return row


def block_corners(mask, size):
    # левые верхние углы квадратов, которые целиком лежат в долине
    h, w = mask.shape
    return [
        (r, c)
        for r in range(h - size + 1)
        for c in range(w - size + 1)
        if mask[r : r + size, c : c + size].all()
    ]


def detection_delay(stack, days, noisy, src, corner, size, warming, start):
    dates = stack["dates"]
    r, c = corner
    block = stack["rel"][:, r : r + size, c : c + size].copy()
    block[dates >= start] += warming
    z = pixel_zscore(block, dates, src["season_window"], src["min_years"], src["mad_floor"])
    # испорченные снимки берем из настоящего ряда: пятно в пару гектаров их не меняет
    z[noisy] = np.nan
    inside = np.ones((size, size), dtype=bool)
    changed, _ = changed_mask(z, days, inside, {**src, "max_noisy_share": 1.0})
    found = (dates >= start) & (changed_area(changed, RESOLUTION) > src["min_area"])
    if not found.any():
        return None
    delay = (dates[found][0] - start).days
    return delay if delay <= WAIT_DAYS else None


def power_row(stack, days, noisy, src, size, warming, season, years, rng):
    corners = block_corners(stack["mask"], size)
    month = 1 if season == "зима" else 7
    delays = []
    for _ in range(RUNS):
        start = pd.Timestamp(int(rng.choice(years)), month, int(rng.integers(1, 28)))
        corner = corners[rng.integers(len(corners))]
        delays.append(detection_delay(stack, days, noisy, src, corner, size, warming, start))
    caught = [d for d in delays if d is not None]
    return {
        "season": season,
        "size_ha": round(size * size * RESOLUTION**2 / 10_000, 1),
        "warming": warming,
        "detected": round(len(caught) / RUNS, 2),
        "median_delay": float(np.median(caught)) if caught else None,
    }


def main():
    cfg = load_config()
    rule = next(r for r in load_rules(cfg) if r["source"] == "thermal")
    src = {**cfg["source_by_id"]["thermal"], "min_area": rule["value"]}
    stack = prepare(sorted(CACHE.glob("*.npz")), src)
    dates, days, mask = stack["dates"], stack["days"], stack["mask"]
    z = pixel_zscore(stack["rel"], dates, src["season_window"], src["min_years"], src["mad_floor"])
    # первые годы уходят на норму, годы оползней не идут ни в ложные, ни в старты пятна
    slide_years = {pd.Timestamp(d).year for d in src["events"]}
    years = sorted(set(dates[np.isfinite(z).any(axis=(1, 2))].year) - slide_years)
    grid = [
        {**src, "pixel_z": zt, "min_area": a, "max_noisy_share": n}
        for n in NOISY_GRID
        for zt in Z_GRID
        for a in AREA_GRID
    ]
    table = pd.DataFrame([real_row(z, days, dates, mask, g, years) for g in grid])
    table.to_csv(PRE / "thermal_rule_eval.csv", index=False)
    print(f"годы с нормой {years[0]}-{years[-1]} без лет оползней, снимков {len(dates)}")
    print(table.to_string(index=False))

    _, noisy = changed_mask(z, days, mask, src)
    rng = np.random.default_rng(0)
    power = pd.DataFrame(
        [
            power_row(stack, days, noisy, src, size, warming, season, years, rng)
            for season in ("зима", "лето")
            for size in SIZES
            for warming in WARMING
        ]
    )
    power.to_csv(PRE / "thermal_power.csv", index=False)
    print(f"\nвнедренное пятно: z {src['pixel_z']}, больше {src['min_area']} га, {RUNS} прогонов")
    print(power.to_string(index=False))


if __name__ == "__main__":
    main()
