"""выбрать кадры фотоловушек и прогнать их через speciesnet.

два набора:
- lila: размеченные кадры caltech camera traps (калифорния), на них считаем метрики
- kamchatka: фото млекопитающих камчатки из inaturalist, это демо-лента

запуск: make precompute-speciesnet, нужен extra ml и интернет
сырые ответы модели лежат в data/cache/speciesnet, разбор в scripts/parse_speciesnet.py
"""

import json
import logging
import sys
import time

import httpx
import pandas as pd

from ecomon.bio.inat import download, search_photos
from ecomon.config import ROOT, load_models_config

log = logging.getLogger("precompute_speciesnet")

CACHE = ROOT / "data" / "cache"
LILA_DIR = CACHE / "lila"
RAW_DIR = CACHE / "speciesnet"
LILA_BASE = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps"
LILA_IMAGES = "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images"
LILA_LABELS = LILA_DIR / "caltech_images_20210113.json"
LILA_BOXES = LILA_DIR / "caltech_bboxes_20200316.json"
KAMCHATKA = (55.5, 159.5, 400)
HEADERS = {"User-Agent": "eco-monitor/0.1 (student project)"}
SEED = 42


def lila_tables():
    labels = json.loads(LILA_LABELS.read_text())
    boxes = json.loads(LILA_BOXES.read_text())
    cats = {c["id"]: c["name"] for c in labels["categories"]}
    images = pd.DataFrame(labels["images"])[["id", "file_name", "seq_id", "location"]]
    ann = pd.DataFrame(labels["annotations"])
    ann["name"] = ann["category_id"].map(cats)
    names = ann.groupby("image_id")["name"].agg(lambda s: ";".join(sorted(set(s))))
    images["truth"] = images["id"].map(names)
    # в caltech метки ставятся на всю серию кадров, поэтому животное могло уже уйти из кадра.
    # берем животных только с размеченными рамками, там оно точно есть
    boxed = {a["image_id"] for a in boxes["annotations"] if a.get("bbox")}
    images["boxed"] = images["id"].isin(boxed)
    return images


def pick_lila(images, cfg):
    one_per_seq = images.sample(frac=1, random_state=SEED).drop_duplicates("seq_id")
    empty = one_per_seq[one_per_seq["truth"] == "empty"]
    empty = empty.sample(n=cfg["lila_empty"], random_state=SEED)
    animals = one_per_seq[
        one_per_seq["boxed"] & ~one_per_seq["truth"].str.contains("empty|car|;", regex=True)
    ]
    animals = animals.groupby("truth").head(cfg["lila_per_class"])
    # берем по кругу по классам, чтобы редкие виды тоже попали в выборку
    rank = animals.groupby("truth").cumcount()
    animals = animals.assign(rank=rank).sort_values(["rank", "truth"]).head(cfg["lila_animals"])
    return pd.concat([empty, animals.drop(columns="rank")]).reset_index(drop=True)


def download_lila(client, picked):
    paths = []
    for row in picked.itertuples():
        path = LILA_DIR / "images" / row.file_name
        download(client, f"{LILA_IMAGES}/{row.file_name}", path)
        paths.append(str(path))
    return paths


def download_kamchatka(client, cfg):
    lat, lon, radius = KAMCHATKA
    photos = pd.DataFrame(search_photos(client, lat, lon, radius, cfg["kamchatka_photos"]))
    paths = []
    for row in photos.itertuples():
        path = CACHE / "kamchatka" / f"{row.photo_id}.jpg"
        download(client, row.url, path)
        paths.append(str(path))
        time.sleep(0.3)
    photos["path"] = paths
    return photos


def run_speciesnet(model, paths, country, admin1, out):
    t0 = time.perf_counter()
    model.predict(
        filepaths=paths,
        country=country,
        admin1_region=admin1,
        batch_size=8,
        progress_bars=True,
        predictions_json=str(out),
    )
    elapsed = time.perf_counter() - t0
    log.info("speciesnet %s: %d кадров за %.0f с", country, len(paths), elapsed)
    return elapsed


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_models_config()["speciesnet"]
    # можно пересчитать один набор: python scripts/precompute_speciesnet.py kamchatka
    parts = sys.argv[1:] or ["kamchatka", "lila"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    timing_path = RAW_DIR / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}

    from speciesnet import SpeciesNet

    with httpx.Client(timeout=60, follow_redirects=True, headers=HEADERS) as client:
        if "kamchatka" in parts:
            photos = download_kamchatka(client, cfg)
            photos.to_csv(RAW_DIR / "kamchatka_photos.csv", index=False)
        if "lila" in parts:
            if not LILA_BOXES.exists():
                download(client, f"{LILA_BASE}/labels/{LILA_BOXES.name}", LILA_BOXES)
            picked = pick_lila(lila_tables(), cfg)
            picked["path"] = download_lila(client, picked)
            picked.to_csv(RAW_DIR / "lila_picked.csv", index=False)
            log.info("lila: %s", picked["truth"].value_counts().to_dict())

    # модель грузится один раз, время ниже без загрузки
    model = SpeciesNet(cfg["model"])
    if "kamchatka" in parts:
        paths = photos["path"].tolist()
        timing["kamchatka_s"] = run_speciesnet(
            model, paths, "RUS", None, RAW_DIR / "kamchatka.json"
        )
        timing["kamchatka_frames"] = len(paths)
    if "lila" in parts:
        paths = picked["path"].tolist()
        timing["lila_s"] = run_speciesnet(model, paths, "USA", "CA", RAW_DIR / "lila.json")
        timing["lila_frames"] = len(paths)
    timing_path.write_text(json.dumps(timing))
    print(timing)


if __name__ == "__main__":
    main()
