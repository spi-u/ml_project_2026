"""виртуальный звуковой регистратор.

настоящего регистратора в кроноцком заповеднике у нас нет, поэтому день записи собирается
из реальных клипов inaturalist, а детекции это реальные оценки birdnet на этих клипах.
синтетическое только расписание: какие виды поют в какой день, когда вид пропал,
когда регистратор не работал. все строки помечаются is_synthetic.
"""

import numpy as np
import pandas as pd

RECORDER_VARIABLE = "recorder_clips"


def week_start(year, week):
    # у birdnet год из 48 недель, по 4 на месяц
    month = (week - 1) // 4 + 1
    day = ((week - 1) % 4) * 7 + 1
    return pd.Timestamp(year=year, month=month, day=day)


def arrival_dates(geo, labels, year, min_conf):
    """первая неделя, с которой geo-модель birdnet ждет вид в этом месте."""
    out = {}
    for code, label in labels.items():
        weeks = geo[(geo["label"] == label) & (geo["confidence"] >= min_conf)]["week"]
        out[code] = week_start(year, int(weeks.min())) if len(weeks) else None
    return out


def rainy_days(weather_hourly, rain_mm):
    rain = weather_hourly["precipitation"].resample("1D").sum()
    return set(rain[rain > rain_mm].index.normalize())


def day_clips(rng, pools, background, present, rcfg, rainy):
    factor = rcfg["rain_factor"] if rainy else 1.0
    chosen = []
    for code, activity in present.items():
        n = rng.binomial(rcfg["clips_per_day"], activity * factor)
        chosen += list(rng.choice(pools[code], size=n)) if n else []
    chosen += list(rng.choice(background, size=rcfg["background_clips"]))
    return chosen


def simulate(clips, thresholds, arrivals, rainy, rcfg, site_id):
    rng = np.random.default_rng(rcfg["seed"])
    clips = clips.reset_index(drop=True)
    codes = list(thresholds)
    pools = {c: np.flatnonzero(clips["truth"] == c) for c in codes}
    background = np.flatnonzero(clips["truth"] == "other")
    gone_code = rcfg["gone"]["code"]
    gone_from = pd.Timestamp(rcfg["gone"]["from"])
    off_from, off_to = (pd.Timestamp(d) for d in rcfg["offline"])
    rows = []
    for day in pd.date_range(rcfg["start"], rcfg["end"], freq="1D"):
        if off_from <= day <= off_to:
            continue
        present = {
            c: rcfg["activity"][c]
            for c in codes
            if arrivals.get(c) is not None
            and arrivals[c] <= day
            and not (c == gone_code and day >= gone_from)
        }
        picked = clips.loc[day_clips(rng, pools, background, present, rcfg, day in rainy)]
        rows.append(row(day, site_id, RECORDER_VARIABLE, len(picked), np.nan, len(picked)))
        for c in codes:
            scores = picked["score_" + c]
            hits = int((scores >= thresholds[c]).sum())
            true_n = int((picked["truth"] == c).sum())
            rows.append(row(day, site_id, c, hits, scores.max() if len(scores) else 0.0, true_n))
    return pd.DataFrame(rows)


def row(day, site_id, variable, value, confidence, true_clips):
    return {
        "date": day.date().isoformat(),
        "site_id": site_id,
        "variable": variable,
        "value": value,
        "confidence": round(float(confidence), 4) if not pd.isna(confidence) else np.nan,
        "true_clips": true_clips,
        "is_synthetic": True,
    }
