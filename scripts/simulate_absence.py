"""сколько ложных оповещений о пропаже дает правило и как быстро оно находит настоящую.

запуск: make simulate-absence [SEASONS=100]. частота регистрации каждого вида берется
из recorder.csv. разыгрываются сезоны по 60 дней, где вид никуда не девается, и такие же
сезоны, где он пропадает на 36 день. погода не учитывается: дни с дождем просто
выпадают из ряда и на длину тишины в пригодных днях не влияют
"""

import sys

import numpy as np
import pandas as pd

from ecomon.alerting.rules import absence_hits
from ecomon.config import ROOT, load_config, load_models_config, load_rules

DAYS = 60
GONE_DAY = 35
ALPHAS = [0.01, 0.001, 0.0001]


def detection_rates(recorder, codes, gone):
    rates = {}
    for code in codes:
        days = recorder[recorder["variable"] == code].sort_values("date")
        days = days[days["date"] >= days.loc[days["value"] > 0, "date"].min()]
        if code == gone["code"]:
            days = days[days["date"] < pd.Timestamp(gone["from"])]
        rates[code] = float((days["value"] > 0).mean())
    return rates


def season(rng, rate, gone_day=None):
    index = pd.date_range("2023-05-01", periods=DAYS, freq="D")
    detected = pd.Series(rng.random(DAYS) < rate, index=index)
    if gone_day is not None:
        detected.iloc[gone_day:] = False
    return detected, pd.Series(True, index=index)


def simulate(rates, alpha, rule, seasons, seed=0):
    rng = np.random.default_rng(seed)
    params = (alpha, rule["baseline"], rule["min_baseline_days"])
    false_alarms, delays = 0, []
    for _ in range(seasons):
        for rate in rates.values():
            false_alarms += len(absence_hits(*season(rng, rate), *params))
            detected, valid = season(rng, rate, GONE_DAY)
            gone = detected.index[GONE_DAY]
            hits = [h for h in absence_hits(detected, valid, *params) if h.start >= gone]
            # на какой день тишины пришло оповещение
            delays.append((hits[0].start - gone).days + 1 if hits else np.nan)
    delays = pd.Series(delays)
    return {
        "alpha": alpha,
        "ложных за сезон": round(false_alarms / seasons, 2),
        "пропажа найдена": round(delays.notna().mean(), 2),
        "день тишины, медиана": delays.median(),
        "день тишины, 90 процентов": delays.quantile(0.9),
    }


def main():
    seasons = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    rule = next(r for r in load_rules(load_config()) if r["kind"] == "absence")
    gone = load_models_config()["recorder"]["gone"]
    recorder = pd.read_csv(ROOT / "data" / "sample" / "precomputed" / "recorder.csv")
    recorder["date"] = pd.to_datetime(recorder["date"])
    rates = detection_rates(recorder, rule["variables"], gone)
    print("доля дней с регистрацией:", {c: round(r, 2) for c, r in rates.items()})
    print(f"{seasons} сезонов по {DAYS} дней, в конфиге alpha {rule['alpha']:g}")
    table = pd.DataFrame([simulate(rates, a, rule, seasons) for a in ALPHAS])
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
