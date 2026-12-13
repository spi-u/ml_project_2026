import json
import logging
import time

import httpx

log = logging.getLogger(__name__)

RETRY_STATUSES = {429, 500, 502, 503, 504}


class ConnectorError(RuntimeError):
    pass


def get_json(client, url, params, attempts=3, backoff=2.0):
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            resp = client.get(url, params=params)
        except httpx.TransportError as exc:
            last_error = type(exc).__name__
        else:
            if resp.status_code not in RETRY_STATUSES:
                return decode(resp)
            last_error = f"http {resp.status_code}"
        if attempt < attempts:
            log.warning("%s: %s, повтор %d", url, last_error, attempt)
            time.sleep(backoff * attempt)
    raise ConnectorError(f"{url}: {last_error} после {attempts} попыток")


def decode(resp):
    try:
        data = resp.json()
    except ValueError:
        raise ConnectorError(f"{resp.url.host}: ответ не json") from None
    if resp.status_code >= 400 or not isinstance(data, dict) or data.get("error"):
        reason = data.get("reason", "") if isinstance(data, dict) else ""
        raise ConnectorError(f"{resp.url.host}: http {resp.status_code} {reason}".strip())
    return data


def sample_path(sample_dir, source_id, site_id):
    return sample_dir / source_id / f"{site_id}.json"


def save_sample(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")


def load_sample(path):
    if not path.exists():
        raise ConnectorError(f"нет офлайн-среза {path}, запустите make sample")
    return json.loads(path.read_text(encoding="utf-8"))
