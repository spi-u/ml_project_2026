"""скачать клипы из inaturalist и прогнать их через birdnet 3.0.

запуск: make precompute-birdnet, нужен extra ml и интернет
результат: data/sample/precomputed/birdnet_clips.csv и birdnet_geo.csv
аудио остается в data/cache/audio и в git не попадает
"""

import logging
import time

import httpx
import pandas as pd
import soundfile

from ecomon.bio.inat import download, file_ext, search_sounds
from ecomon.config import ROOT, load_config, load_models_config
from ecomon.connectors.base import ConnectorError

log = logging.getLogger("precompute_birdnet")

AUDIO_DIR = ROOT / "data" / "cache" / "audio"
WAV_DIR = ROOT / "data" / "cache" / "audio_wav"
OUT_DIR = ROOT / "data" / "sample" / "precomputed"
GEO_WEEKS = range(14, 27)
HEADERS = {"User-Agent": "eco-monitor/0.1 (student project)"}


def to_wav(src, dst):
    # у части mp3 заголовок обещает больше отсчетов, чем есть, и birdnet падает на пустом окне.
    # поэтому декодируем файл целиком и пишем mono wav с точной длиной
    if not dst.exists():
        data, rate = soundfile.read(str(src), dtype="float32", always_2d=True)
        if len(data) == 0:
            raise RuntimeError("пустой файл")
        soundfile.write(str(dst), data.mean(axis=1), rate, subtype="PCM_16")
    return soundfile.info(str(dst)).duration


def collect(client, label, group, need, max_s):
    taxon = label.split("_")[0]
    candidates = search_sounds(client, taxon, limit=need * 2)
    rows = []
    for rec in candidates:
        if len(rows) >= need:
            break
        raw = AUDIO_DIR / f"{rec['clip_id']}.{file_ext(rec['url'])}"
        path = WAV_DIR / f"{rec['clip_id']}.wav"
        try:
            download(client, rec["url"], raw)
            duration = to_wav(raw, path)
        except (ConnectorError, httpx.HTTPError, RuntimeError) as exc:
            log.warning("%s пропущен: %s", rec["clip_id"], exc)
            continue
        if duration > max_s:
            continue
        rows.append(
            {
                **rec,
                "label": label,
                "group": group,
                "path": str(path),
                "duration_s": round(duration, 1),
            }
        )
        time.sleep(0.3)
    log.info("%s: %d клипов", taxon, len(rows))
    return rows


def collect_all(mcfg):
    rows = []
    with httpx.Client(timeout=60, follow_redirects=True, headers=HEADERS) as client:
        for sp in mcfg["species"]:
            rows += collect(
                client, sp["label"], "target", mcfg["clips_per_species"], mcfg["max_clip_s"]
            )
        for label in mcfg["others"]:
            rows += collect(client, label, "other", mcfg["clips_per_other"], mcfg["max_clip_s"])
    return pd.DataFrame(rows)


def all_labels(mcfg):
    return [sp["label"] for sp in mcfg["species"]] + list(mcfg["others"])


def load_model(mcfg):
    import birdnet

    model = birdnet.load("acoustic", mcfg["version"], mcfg["backend"])
    # латинские имена в birdnet и inat иногда расходятся, проверяем до скачивания
    unknown = sorted(set(all_labels(mcfg)) - set(model.species_list))
    if unknown:
        raise SystemExit(f"нет в словаре birdnet: {unknown}")
    return model


def run_birdnet(model, clips, mcfg):
    labels = all_labels(mcfg)
    t0 = time.perf_counter()
    # порог 0 и все окна: для калибровки нужны и низкие оценки, а не только находки
    result = model.predict(
        clips["path"].tolist(),
        custom_species_list=labels,
        top_k=None,
        default_confidence_threshold=0.0,
    )
    elapsed = time.perf_counter() - t0
    windows = result.to_dataframe()
    log.info("birdnet: %d клипов за %.1f с", len(clips), elapsed)
    return windows, elapsed


def clip_scores(clips, windows, mcfg):
    windows = windows.rename(columns={"input": "path"})
    windows["path"] = windows["path"].astype(str)
    # оценка клипа это максимум по окнам 3 секунды
    best = windows.groupby(["path", "species_name"])["confidence"].max().unstack(fill_value=0.0)
    n_windows = windows.groupby("path")["start_time"].nunique().rename("n_windows")
    out = clips.join(n_windows, on="path")
    for sp in mcfg["species"]:
        col = best[sp["label"]] if sp["label"] in best.columns else 0.0
        out["score_" + sp["code"]] = out["path"].map(col).fillna(0.0).round(4)
    codes = {sp["label"]: sp["code"] for sp in mcfg["species"]}
    out["truth"] = out["label"].map(codes).fillna("other")
    return out.drop(columns=["path"])


def geo_table(mcfg, site):
    import birdnet

    labels = set(all_labels(mcfg))
    geo = birdnet.load("geo", mcfg["version"], mcfg["backend"])
    rows = []
    for week in GEO_WEEKS:
        df = geo.predict(site["lat"], site["lon"], week=week).to_dataframe()
        df = df[df["species_name"].isin(labels)]
        rows += [
            {"week": week, "label": n, "confidence": round(float(c), 3)}
            for n, c in zip(df["species_name"], df["confidence"], strict=True)
        ]
    return pd.DataFrame(rows)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    mcfg = load_models_config()["birdnet"]
    site = load_config()["site_by_id"][mcfg["site"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    model = load_model(mcfg)
    clips = collect_all(mcfg)
    windows, elapsed = run_birdnet(model, clips, mcfg)
    table = clip_scores(clips, windows, mcfg)
    table.to_csv(OUT_DIR / "birdnet_clips.csv", index=False)
    geo_table(mcfg, site).to_csv(OUT_DIR / "birdnet_geo.csv", index=False)
    audio_s = clips["duration_s"].sum()
    print(f"клипов {len(table)}, аудио {audio_s / 60:.1f} мин, birdnet {elapsed:.1f} с")


if __name__ == "__main__":
    main()
