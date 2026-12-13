import hashlib

import pandas as pd

OBS_COLUMNS = ["ts", "site_id", "source", "variable", "value", "unit", "confidence", "is_synthetic"]
KEY_COLUMNS = ["ts", "site_id", "source", "variable"]

ALERT_COLUMNS = [
    "alert_id",
    "fingerprint",
    "rule_id",
    "kind",
    "source",
    "site_id",
    "subject",
    "severity",
    "status",
    "start_ts",
    "end_ts",
    "value",
    "threshold",
    "score",
    "message",
    "created_at",
    "notified_at",
    "delivery",
]

SEVERITIES = ["info", "warning", "critical"]


class SchemaError(ValueError):
    pass


def short_hash(raw):
    return hashlib.sha1(raw.encode(), usedforsecurity=False).hexdigest()[:16]


def make_alert_id(rule_id, site_id, subject, start):
    start_key = start.isoformat() if start is not None else "none"
    return short_hash(f"{rule_id}|{site_id}|{subject}|{start_key}")


def make_fingerprint(rule_id, site_id, subject):
    # одно и то же явление в одной точке, без даты начала эпизода
    return short_hash(f"{rule_id}|{site_id}|{subject}")


def validate_observations(df):
    missing = set(OBS_COLUMNS) - set(df.columns)
    if missing:
        raise SchemaError(f"нет колонок: {sorted(missing)}")
    out = df[OBS_COLUMNS].copy()
    if out.empty:
        return out
    ts = pd.to_datetime(out["ts"])
    if ts.dt.tz is None:
        raise SchemaError("время должно быть с часовым поясом")
    out["ts"] = ts.dt.tz_convert("UTC")
    for col in ["site_id", "source", "variable"]:
        if out[col].isna().any() or (out[col].astype(str).str.strip() == "").any():
            raise SchemaError(f"пустые значения в {col}")
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype("float64")
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").astype("float64")
    out["is_synthetic"] = out["is_synthetic"].fillna(False).astype(bool)
    return out.drop_duplicates(subset=KEY_COLUMNS, keep="last").reset_index(drop=True)
