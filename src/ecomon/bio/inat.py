import time

from ecomon.connectors.base import ConnectorError, get_json

API_URL = "https://api.inaturalist.org/v1/observations"
# только лицензии, которые разрешают показывать файл с указанием автора, без nd
OPEN_LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"
EUROPE_ASIA = "97391,97395"
# m4a и aac не читает soundfile, а значит и birdnet
# китообразные, ластоногие, калан
MARINE_MAMMALS = "152871,372843,41859"
AUDIO_EXTS = {"wav", "mp3", "flac", "ogg"}
PAGE_SIZE = 100
MAX_PAGES = 5


def file_ext(url):
    ext = url.split("?")[0].rsplit(".", 1)[-1].lower()
    # mpga это тот же mp3, но birdnet смотрит на расширение
    return "mp3" if ext == "mpga" else ext


def fetch_pages(client, params, limit, pick, pause=1.0):
    found = []
    for page in range(1, MAX_PAGES + 1):
        data = get_json(client, API_URL, {**params, "page": page, "per_page": PAGE_SIZE})
        for obs in data.get("results", []):
            found.extend(pick(obs))
        if len(found) >= limit or page * PAGE_SIZE >= data.get("total_results", 0):
            break
        # api inaturalist просит не чаще запроса в секунду
        time.sleep(pause)
    return found


def search_sounds(client, taxon_name, limit, per_user=2, place_id=EUROPE_ASIA):
    params = {
        "taxon_name": taxon_name,
        "sounds": "true",
        "quality_grade": "research",
        "sound_license": OPEN_LICENSES,
        "place_id": place_id,
    }
    users = {}

    def pick(obs):
        # не больше двух записей от одного автора, иначе выборка про одного человека и один микрофон
        user = obs.get("user", {}).get("id")
        if users.get(user, 0) >= per_user:
            return []
        for sound in obs.get("sounds", []):
            url = sound.get("file_url") or ""
            if file_ext(url) in AUDIO_EXTS and sound.get("license_code"):
                users[user] = users.get(user, 0) + 1
                return [sound_record(obs, sound, taxon_name)]
        return []

    return fetch_pages(client, params, limit, pick)[:limit]


def sound_record(obs, sound, taxon_name):
    return {
        "clip_id": f"inat_s{sound['id']}",
        "obs_id": obs["id"],
        "taxon": taxon_name,
        "url": sound["file_url"],
        "license": sound["license_code"],
        "attribution": sound.get("attribution", ""),
    }


def search_photos(client, lat, lon, radius_km, limit, per_taxon=3, taxon_id=40151):
    # 40151 это млекопитающие. морских убираем: фотоловушки ставят на суше
    params = {
        "taxon_id": taxon_id,
        "without_taxon_id": MARINE_MAMMALS,
        "lat": lat,
        "lng": lon,
        "radius": radius_km,
        "photos": "true",
        "quality_grade": "research",
        "photo_license": OPEN_LICENSES,
        # аннотация "признак присутствия: само животное", иначе попадают следы и помет
        "term_id": 22,
        "term_value_id": 24,
    }
    taxa = {}

    def pick(obs):
        name = obs.get("taxon", {}).get("name", "")
        photos = [p for p in obs.get("photos", []) if p.get("license_code")]
        if not photos or taxa.get(name, 0) >= per_taxon:
            return []
        taxa[name] = taxa.get(name, 0) + 1
        photo = photos[0]
        return [
            {
                "photo_id": f"inat_p{photo['id']}",
                "obs_id": obs["id"],
                "taxon": name,
                "common_name": obs.get("taxon", {}).get("preferred_common_name", ""),
                "url": photo["url"].replace("/square.", "/medium."),
                "license": photo["license_code"],
                "attribution": photo.get("attribution", ""),
            }
        ]

    return fetch_pages(client, params, limit, pick)[:limit]


def download(client, url, path):
    if path.exists() and path.stat().st_size > 0:
        return path
    resp = client.get(url)
    if resp.status_code != 200:
        raise ConnectorError(f"{url}: http {resp.status_code}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(resp.content)
    tmp.rename(path)
    return path
