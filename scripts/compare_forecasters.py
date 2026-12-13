"""chronos-bolt-small против robust z из правил на суточных рядах демо.

в настоящие ряды погоды и воздуха 2023 года внедряем всплески известной высоты.
порог каждого метода подгоняем под одинаковое число ложных тревог на чистых рядах,
потом смотрим, какую долю всплесков ловит каждый. оценка в день t видит только дни до t.
нужна база демо (make demo) и extra ml. запуск: make compare-forecasters
"""

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

from ecomon.alerting.rules import robust_zscore
from ecomon.config import load_config, resolve
from ecomon.storage import Storage

MODEL = "amazon/chronos-bolt-small"
SERIES = [
    ("air", "pm2_5"),
    ("air", "pm10"),
    ("weather", "temperature_2m"),
    ("weather", "wind_speed_10m"),
]
WARMUP = 30
# высота всплеска в робастных сигмах ряда и его длина в днях
MAGNITUDES = [3, 5, 8]
LENGTHS = [1, 2, 3]
RUNS = 30
FA_PER_MONTH = 0.5
RULE_Z = 4.0
DAYS_PER_MONTH = 30.4
# половина 80 процентного интервала нормального распределения в сигмах
Z80 = 1.2816
SEED = 7


def load_series(cfg):
    out = {}
    with Storage(resolve(cfg["demo"]["db_path"]), read_only=True) as storage:
        for source, variable in SERIES:
            obs = storage.load_observations(source=source, variable=variable)
            for site_id, group in obs.groupby("site_id"):
                daily = group.set_index("ts")["value"].resample("1D").mean().dropna()
                out[f"{site_id}/{variable}"] = daily.to_numpy()
    if not out:
        raise SystemExit("нет рядов в базе демо, сначала make demo")
    return out


def robust_scores(x):
    s = pd.Series(x, index=pd.date_range("2023-01-01", periods=len(x), freq="D"))
    z, _ = robust_zscore(s, "30D", 10)
    return z.fillna(-np.inf).to_numpy()


def chronos_quantiles(pipe, contexts):
    rows = []
    for i in range(0, len(contexts), 256):
        batch = [torch.tensor(c, dtype=torch.float32) for c in contexts[i : i + 256]]
        q, _ = pipe.predict_quantiles(batch, prediction_length=1, quantile_levels=[0.1, 0.5, 0.9])
        rows.append(q[:, 0, :].numpy())
    return np.concatenate(rows)


def chronos_scores(q, values):
    # разница с медианой прогноза в сигмах, сигму берем из ширины 80 процентного интервала
    sigma = (q[:, 2] - q[:, 0]) / (2 * Z80)
    return (values - q[:, 1]) / np.maximum(sigma, 1e-6)


def injections(series):
    rng = np.random.default_rng(SEED)
    jobs = []
    for key, x in series.items():
        scale = 1.4826 * np.median(np.abs(x - np.median(x)))
        for m in MAGNITUDES:
            for r in range(RUNS):
                length = LENGTHS[r % len(LENGTHS)]
                start = int(rng.integers(WARMUP + 30, len(x) - length))
                y = x.copy()
                y[start : start + length] += m * scale
                jobs.append({"key": key, "m": m, "y": y, "days": range(start, start + length)})
    return jobs


def clean_part(pipe, series):
    contexts, values, robust = [], [], []
    for x in series.values():
        z = robust_scores(x)
        for t in range(WARMUP, len(x)):
            contexts.append(x[:t])
            values.append(x[t])
            robust.append(z[t])
    q = chronos_quantiles(pipe, contexts)
    values = np.array(values)
    return {
        "robust": np.array(robust),
        "chronos": chronos_scores(q, values),
        "coverage_robust": float(np.mean(np.abs(robust) <= Z80)),
        "coverage_chronos": float(np.mean((values >= q[:, 0]) & (values <= q[:, 2]))),
        "months": len(values) / DAYS_PER_MONTH,
    }


def event_part(pipe, jobs):
    contexts, values, owner = [], [], []
    for i, job in enumerate(jobs):
        for t in job["days"]:
            contexts.append(job["y"][:t])
            values.append(job["y"][t])
            owner.append(i)
    chronos = chronos_scores(chronos_quantiles(pipe, contexts), np.array(values))
    best = {"robust": np.full(len(jobs), -np.inf), "chronos": np.full(len(jobs), -np.inf)}
    for i, job in enumerate(jobs):
        z = robust_scores(job["y"])
        best["robust"][i] = max(z[t] for t in job["days"])
    for i, score in zip(owner, chronos, strict=True):
        best["chronos"][i] = max(best["chronos"][i], score)
    return best


def summarize(clean, best, jobs):
    mags = np.array([job["m"] for job in jobs])
    rows = []
    for method in ["robust", "chronos"]:
        scores = clean[method]
        # порог, при котором на чистых рядах FA_PER_MONTH ложных тревог на ряд в месяц
        matched = float(np.quantile(scores, 1 - FA_PER_MONTH / DAYS_PER_MONTH))
        row = {
            "method": "robust z, как в правилах" if method == "robust" else "chronos-bolt-small",
            "coverage_80": round(clean[f"coverage_{method}"], 3),
            "fa_month_at_4": round(float(np.sum(scores > RULE_Z)) / clean["months"], 2),
            "threshold_matched": round(matched, 2),
        }
        for m in MAGNITUDES:
            hit = best[method][mags == m] > matched
            row[f"recall_{m}sigma"] = round(float(hit.mean()), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    series = load_series(cfg)
    pipe = BaseChronosPipeline.from_pretrained(MODEL, device_map="cpu", dtype=torch.float32)
    clean = clean_part(pipe, series)
    jobs = injections(series)
    table = summarize(clean, event_part(pipe, jobs), jobs)
    out = resolve(cfg["sample_dir"]) / "precomputed" / "forecast_compare.csv"
    table.to_csv(out, index=False)
    print(f"рядов {len(series)}, всплесков {len(jobs)}, ложных тревог подогнано {FA_PER_MONTH}")
    print(table.to_string(index=False))
    print(f"записано в {out}")


if __name__ == "__main__":
    main()
