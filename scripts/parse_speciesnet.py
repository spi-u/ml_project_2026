"""разобрать сырые ответы speciesnet в таблицы и картинки для веб-панели.

запуск: make parse-speciesnet, после scripts/precompute_speciesnet.py. модель не нужна
результат: data/sample/precomputed/speciesnet_*.csv и gallery/*.jpg
"""

import json

import pandas as pd
from PIL import Image

from ecomon.bio.camera import draw_boxes, parse_prediction, review_queue
from ecomon.config import ROOT, load_models_config

RAW_DIR = ROOT / "data" / "cache" / "speciesnet"
OUT_DIR = ROOT / "data" / "sample" / "precomputed"
GALLERY = OUT_DIR / "gallery"
THUMB_PX = 640
QUEUE_THUMBS = 12


def predictions(name):
    raw = json.loads((RAW_DIR / f"{name}.json").read_text())
    return pd.DataFrame([parse_prediction(p) for p in raw["predictions"]])


def thumbnail(src, boxes, dst, min_conf):
    with Image.open(src) as img:
        img.thumbnail((THUMB_PX, THUMB_PX))
        draw_boxes(img, json.loads(boxes), min_conf=min_conf).save(dst, quality=85)
    return dst.name


def main():
    cfg = load_models_config()["speciesnet"]
    GALLERY.mkdir(parents=True, exist_ok=True)
    for old in GALLERY.glob("*.jpg"):
        old.unlink()

    picked = pd.read_csv(RAW_DIR / "lila_picked.csv")
    lila = picked.merge(predictions("lila"), left_on="path", right_on="filepath")
    lila["is_animal"] = lila["truth"] != "empty"
    queue = review_queue(lila, cfg["detector_threshold"], cfg["accept_score"])
    lila["thumb"] = ""
    for idx in queue.head(QUEUE_THUMBS).index:
        name = f"lila_{lila.at[idx, 'id']}.jpg"
        lila.at[idx, "thumb"] = thumbnail(
            lila.at[idx, "path"], lila.at[idx, "boxes"], GALLERY / name, cfg["detector_threshold"]
        )
    cols = [
        "id",
        "location",
        "truth",
        "is_animal",
        "det_animal",
        "det_human",
        "det_vehicle",
        "taxonomy",
        "species",
        "species_score",
        "boxes",
        "thumb",
    ]
    lila[cols].rename(columns={"id": "image_id"}).to_csv(
        OUT_DIR / "speciesnet_lila.csv", index=False
    )

    photos = pd.read_csv(RAW_DIR / "kamchatka_photos.csv")
    kam = photos.merge(predictions("kamchatka"), left_on="path", right_on="filepath")
    kam["thumb"] = [
        thumbnail(r.path, r.boxes, GALLERY / f"{r.photo_id}.jpg", cfg["detector_threshold"])
        for r in kam.itertuples()
    ]
    kam = kam.drop(columns=["path", "filepath"])
    kam.to_csv(OUT_DIR / "speciesnet_kamchatka.csv", index=False)

    timing = json.loads((RAW_DIR / "timing.json").read_text())
    (OUT_DIR / "speciesnet_timing.json").write_text(json.dumps(timing))
    print(f"lila {len(lila)} кадров, камчатка {len(kam)} фото, очередь {len(queue)}")


if __name__ == "__main__":
    main()
