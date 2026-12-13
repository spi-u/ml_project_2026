"""проверка, что предобученные модели скачиваются и работают на cpu, и замер времени.

запуск: uv sync --extra ml && uv run python scripts/check_models.py
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "check_models"

SOUNDSCAPE_URL = (
    "https://raw.githubusercontent.com/birdnet-team/birdnet/main/example/soundscape.wav"
)
INAT_URL = "https://api.inaturalist.org/v1/observations"
KRONOTSKY = (54.5, 160.5)


def download(url, path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    return path


def kamchatka_bear_photo():
    params = {
        "taxon_name": "Ursus arctos",
        "lat": KRONOTSKY[0],
        "lng": KRONOTSKY[1],
        "radius": 300,
        "photos": "true",
        "quality_grade": "research",
        "photo_license": "cc-by,cc-by-nc,cc0",
        "per_page": 1,
    }
    resp = httpx.get(INAT_URL, params=params, timeout=30)
    resp.raise_for_status()
    obs = resp.json()["results"][0]
    url = obs["photos"][0]["url"].replace("square", "medium")
    print(f"фото inaturalist: наблюдение {obs['id']}, лицензия {obs['photos'][0]['license_code']}")
    return download(url, CACHE / "images" / f"inat_{obs['id']}.jpg")


def check_birdnet():
    import birdnet

    wav = download(SOUNDSCAPE_URL, CACHE / "soundscape.wav")
    t0 = time.perf_counter()
    model = birdnet.load("acoustic", "3.0", "onnx")
    t1 = time.perf_counter()
    result = model.predict(str(wav))
    t2 = time.perf_counter()
    det = result.to_dataframe()
    print(f"birdnet: загрузка {t1 - t0:.1f} с, анализ {t2 - t1:.1f} с")
    print(det[["start_time", "species_name", "confidence"]].head(5).to_string(index=False))

    geo = birdnet.load("geo", "3.0", "onnx")
    species = geo.predict(KRONOTSKY[0], KRONOTSKY[1], week=22).to_set()
    print(f"geo-модель: {len(species)} видов ожидается в кроноцком заповеднике на 22 неделе")
    return {
        "load_s": round(t1 - t0, 1),
        "predict_s": round(t2 - t1, 1),
        "geo_species": len(species),
    }


def check_speciesnet():
    image = kamchatka_bear_photo()
    out = CACHE / "speciesnet.json"
    cmd = [
        sys.executable,
        "-m",
        "speciesnet.scripts.run_model",
        "--filepaths",
        str(image),
        "--predictions_json",
        str(out),
        "--country",
        "RUS",
    ]
    out.unlink(missing_ok=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        sys.exit("speciesnet упал:\n" + proc.stderr[-2000:])
    elapsed = time.perf_counter() - t0
    pred = json.loads(out.read_text())["predictions"][0]
    detections = pred.get("detections") or [{}]
    top = detections[0]
    cls = top.get("processed_classification", {})
    species = cls.get("class", "").split(";")[-1] or None
    print(f"speciesnet: {elapsed:.1f} с на один кадр вместе с загрузкой моделей")
    print(f"  детектор: {top.get('label')} ({top.get('conf', 0):.2f})")
    print(f"  классификатор: {species} ({cls.get('score', 0):.2f})")
    return {"total_s": round(elapsed, 1), "detection": top.get("label"), "species": species}


if __name__ == "__main__":
    report = {"birdnet": check_birdnet(), "speciesnet": check_speciesnet()}
    print(json.dumps(report, ensure_ascii=False, indent=2))
