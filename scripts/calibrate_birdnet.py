"""подобрать пороги birdnet по клипам inaturalist и записать их в config/models.yaml.

запуск: make calibrate, после scripts/precompute_birdnet.py. модель не нужна
результат: data/sample/precomputed/birdnet_calibration.csv и пороги в models.yaml
"""

import re

import pandas as pd

from ecomon.bio.calibration import calibrate
from ecomon.config import CONFIG_DIR, ROOT, load_models_config

PRE = ROOT / "data" / "sample" / "precomputed"
MODELS_YAML = CONFIG_DIR / "models.yaml"
DIGITS = 3


def write_thresholds(text, thresholds):
    # правим только числа порогов, чтобы не потерять порядок и комментарии в yaml
    for code, value in thresholds.items():
        pattern = rf"(- code: {code}\n\s+label: [^\n]*\n\s+threshold: )[0-9.]+"
        text, n = re.subn(pattern, rf"\g<1>{value}", text)
        if n != 1:
            raise SystemExit(f"не нашел порог {code} в {MODELS_YAML.name}")
    return text


def main():
    bird = load_models_config()["birdnet"]
    codes = [sp["code"] for sp in bird["species"]]
    clips = pd.read_csv(PRE / "birdnet_clips.csv")
    table = calibrate(clips, codes, bird["target_precision"])
    table.round(4).to_csv(PRE / "birdnet_calibration.csv", index=False)
    print(table.round(3).to_string(index=False))

    missing = table[table["threshold"].isna()]["code"].tolist()
    if missing:
        raise SystemExit(f"оценка модели не связана с правильностью, порог не подобрать: {missing}")
    thresholds = {r.code: round(r.threshold, DIGITS) for r in table.itertuples()}
    MODELS_YAML.write_text(write_thresholds(MODELS_YAML.read_text(), thresholds))
    print("пороги записаны:", thresholds)


if __name__ == "__main__":
    main()
