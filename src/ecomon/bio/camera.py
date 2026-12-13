import json

import numpy as np
import pandas as pd
from PIL import ImageDraw

# классы caltech camera traps через таксоны speciesnet. порядок важен: сначала узкие
CCT_TAXA = [
    ("mountain_lion", ";puma;concolor;"),
    ("bobcat", ";lynx;rufus;"),
    ("cat", ";felis;catus;"),
    ("dog", ";canis;familiaris;"),
    ("coyote", ";canis;latrans;"),
    ("fox", ";urocyon;"),
    ("fox", ";vulpes;"),
    ("cow", ";bos;taurus;"),
    ("deer", ";cervidae;"),
    ("raccoon", ";procyonidae;"),
    ("opossum", ";didelphidae;"),
    ("skunk", ";mephitidae;"),
    ("badger", ";taxidea;"),
    ("rabbit", ";leporidae;"),
    ("squirrel", ";sciuridae;"),
    ("rodent", ";rodentia;"),
    ("bird", "aves;"),
    ("lizard", ";squamata;"),
]
BOX_COLORS = {"animal": "#ffb000", "human": "#dc3c3d", "vehicle": "#257de0"}


def common_name(label):
    return (label or "").split(";")[-1]


def parse_prediction(pred):
    """один ответ speciesnet в плоскую строку: лучшие уверенности детектора и вид."""
    dets = pred.get("detections") or []
    best = {"animal": 0.0, "human": 0.0, "vehicle": 0.0}
    for det in dets:
        best[det["label"]] = max(best.get(det["label"], 0.0), det["conf"])
    animals = [d for d in dets if d["label"] == "animal"]
    top = max(animals, key=lambda d: d["conf"]) if animals else {}
    cls = top.get("processed_classification") or {}
    boxes = [
        {
            "label": d["label"],
            "conf": round(d["conf"], 3),
            "bbox": d["bbox"],
            "name": common_name((d.get("processed_classification") or {}).get("class")),
        }
        for d in dets
    ]
    return {
        "filepath": pred.get("filepath"),
        "det_animal": best["animal"],
        "det_human": best["human"],
        "det_vehicle": best["vehicle"],
        "taxonomy": cls.get("class", ""),
        "species": common_name(cls.get("class")),
        "species_score": cls.get("score", 0.0),
        "boxes": json.dumps(boxes, ensure_ascii=False),
    }


def to_cct(taxonomy):
    text = f";{taxonomy};"
    for name, key in CCT_TAXA:
        if key in text:
            return name
    return "animal"


def filter_curve(frames, thresholds):
    """доля отсеянных кадров и полнота по животным при разных порогах детектора."""
    animal = frames["is_animal"].to_numpy()
    conf = frames["det_animal"].to_numpy()
    rows = []
    for t in thresholds:
        kept = conf >= t
        rows.append(
            {
                "threshold": float(t),
                "filtered_share": float(1 - kept.mean()),
                "recall": float(kept[animal].mean()) if animal.any() else np.nan,
                "empty_kept": float(kept[~animal].mean()) if (~animal).any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def is_species_level(taxonomy):
    # uuid;класс;отряд;семейство;род;вид;название. ответы "mammal", "canis species",
    # "no cv result" до вида не доходят, их не принимаем
    parts = taxonomy.split(";") if isinstance(taxonomy, str) else []
    return len(parts) == 7 and parts[4] not in ("", "no cv result") and parts[5] != ""


def triage(frames, det_threshold, accept_score):
    # кадр без животного уходит сразу, уверенный вид принимается автоматически
    kept = frames["det_animal"] >= det_threshold
    species_level = frames["taxonomy"].map(is_species_level).astype(bool)
    auto = kept & species_level & (frames["species_score"] >= accept_score)
    status = np.select([~kept, auto], ["отсеян", "принят"], default="на проверку")
    return frames.assign(status=status)


def funnel(frames, det_threshold, accept_score, seconds_per_frame, season_frames):
    t = triage(frames, det_threshold, accept_score)
    n = len(t)
    counts = t["status"].value_counts()
    review = int(counts.get("на проверку", 0))
    missed = int(((t["status"] == "отсеян") & t["is_animal"]).sum())
    review_share = review / n if n else 0.0
    full_h = season_frames * seconds_per_frame / 3600
    return {
        "frames": n,
        "dropped": int(counts.get("отсеян", 0)),
        "accepted": int(counts.get("принят", 0)),
        "review": review,
        "missed_animals": missed,
        "animals": int(t["is_animal"].sum()),
        "review_share": review_share,
        "season_hours_full": full_h,
        "season_hours_model": full_h * review_share,
        "season_hours_saved": full_h * (1 - review_share),
    }


def confusion(frames, det_threshold):
    animals = frames[frames["is_animal"]].copy()
    found = animals["det_animal"] >= det_threshold
    animals["predicted"] = np.where(found, animals["taxonomy"].map(to_cct), "пропущен")
    return pd.crosstab(animals["truth"], animals["predicted"])


def review_queue(frames, det_threshold, accept_score):
    t = triage(frames, det_threshold, accept_score)
    return t[t["status"] == "на проверку"].sort_values("species_score")


def pixel_box(bbox, size):
    # у speciesnet рамка это доли кадра: x, y, ширина, высота
    w, h = size
    x, y, bw, bh = bbox
    return int(x * w), int(y * h), int((x + bw) * w), int((y + bh) * h)


def draw_boxes(image, boxes, min_conf=0.2):
    img = image.convert("RGB")
    draw = ImageDraw.Draw(img)
    for box in boxes:
        if box["conf"] < min_conf:
            continue
        rect = pixel_box(box["bbox"], img.size)
        color = BOX_COLORS.get(box["label"], "#ffffff")
        draw.rectangle(rect, outline=color, width=max(2, img.size[0] // 200))
        text = box.get("name") or box["label"]
        draw.text((rect[0] + 4, rect[1] + 4), f"{text} {box['conf']:.2f}", fill=color)
    return img
