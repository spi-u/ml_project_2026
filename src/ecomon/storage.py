from pathlib import Path

import duckdb
import pandas as pd

from ecomon.schema import ALERT_COLUMNS, validate_observations

DDL = """
create table if not exists observations (
    ts timestamptz not null,
    site_id varchar not null,
    source varchar not null,
    variable varchar not null,
    value double,
    unit varchar,
    confidence double,
    is_synthetic boolean not null default false,
    primary key (ts, site_id, source, variable)
);
create table if not exists alerts (
    alert_id varchar primary key,
    fingerprint varchar,
    rule_id varchar not null,
    kind varchar not null,
    source varchar,
    site_id varchar not null,
    subject varchar not null,
    severity varchar not null,
    status varchar not null,
    start_ts timestamptz,
    end_ts timestamptz,
    value double,
    threshold double,
    score double,
    message varchar not null,
    created_at timestamptz not null,
    notified_at timestamptz,
    delivery varchar
);
alter table alerts add column if not exists fingerprint varchar;
alter table alerts add column if not exists source varchar;
alter table alerts add column if not exists delivery varchar;
"""

INSERT_OBS = """
insert or replace into observations
    (ts, site_id, source, variable, value, unit, confidence, is_synthetic)
select ts, site_id, source, variable, value, unit, confidence, is_synthetic from incoming
"""

SELECT_OBS = """
select * from observations
where (?::varchar is null or site_id = ?)
  and (?::varchar is null or source = ?)
  and (?::varchar is null or variable = ?)
  and (?::timestamptz is null or ts >= ?)
  and (?::timestamptz is null or ts <= ?)
order by ts
"""

LAST_TS = """
select source, site_id, max(ts) as last_ts from observations
where value is not null and (?::timestamptz is null or ts <= ?)
group by source, site_id
"""

# эпизод может продолжаться, поэтому обновляем конец и пик. уровень, статус и
# судьбу отправки решает менеджер оповещений, их тут не трогаем
UPSERT_ALERT = """
insert into alerts by name
select * from incoming_alerts
on conflict (alert_id) do update set
    end_ts = excluded.end_ts, value = excluded.value,
    score = excluded.score, message = excluded.message
"""

SELECT_ALERTS = """
select * from alerts
where (not ? or delivery is null)
order by case severity when 'critical' then 0 when 'warning' then 1 else 2 end, start_ts desc
limit ?
"""

# по каждому отпечатку время последней отправки, для паузы между повторами
LAST_SENT = """
select fingerprint, max(notified_at) as notified_at from alerts
where notified_at is not null
group by fingerprint
"""


class Storage:
    def __init__(self, path, read_only=False):
        self.path = Path(path)
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.path), read_only=read_only)
        self.con.execute("set TimeZone = 'UTC'")
        if not read_only:
            self.con.execute(DDL)

    def close(self):
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def upsert_observations(self, df):
        clean = validate_observations(df)
        if clean.empty:
            return 0
        self.con.register("incoming", clean)
        try:
            self.con.execute(INSERT_OBS)
        finally:
            self.con.unregister("incoming")
        return len(clean)

    def load_observations(self, site_id=None, source=None, variable=None, start=None, end=None):
        params = []
        for value in [site_id, source, variable, start, end]:
            params += [value, value]
        return self.con.execute(SELECT_OBS, params).df()

    def last_timestamps(self, end=None):
        return self.con.execute(LAST_TS, [end, end]).df()

    def series_keys(self):
        sql = "select distinct source, site_id, variable from observations order by 1, 2, 3"
        return self.con.execute(sql).df()

    def upsert_alerts(self, alerts):
        if not alerts:
            return []
        ids = [a["alert_id"] for a in alerts]
        sql = "select alert_id from alerts where list_contains(?, alert_id)"
        known = {row[0] for row in self.con.execute(sql, [ids]).fetchall()}
        df = pd.DataFrame(alerts, columns=ALERT_COLUMNS)
        for col in ["start_ts", "end_ts", "created_at", "notified_at"]:
            df[col] = pd.to_datetime(df[col], utc=True)
        for col in ["value", "threshold", "score"]:
            df[col] = pd.to_numeric(df[col]).astype("float64")
        self.con.register("incoming_alerts", df)
        try:
            self.con.execute(UPSERT_ALERT)
        finally:
            self.con.unregister("incoming_alerts")
        return [a for a in alerts if a["alert_id"] not in known]

    def list_alerts(self, limit=100, pending_only=False):
        return self.con.execute(SELECT_ALERTS, [pending_only, limit]).df()

    def pending_alerts(self, limit=1000):
        return records(self.list_alerts(limit=limit, pending_only=True))

    def alert_records(self):
        return records(self.list_alerts(limit=1_000_000))

    def last_sent(self):
        rows = self.con.execute(LAST_SENT).fetchall()
        return {fp: pd.Timestamp(ts) for fp, ts in rows}

    def set_delivery(self, alert_id, delivery, severity, message, when):
        sql = """
            update alerts set delivery = ?, severity = ?, message = ?, notified_at = ?
            where alert_id = ?
        """
        self.con.execute(sql, [delivery, severity, message, when, alert_id])

    def set_status(self, alert_id, status):
        self.con.execute("update alerts set status = ? where alert_id = ?", [status, alert_id])


def records(df):
    rows = df.to_dict("records")
    return [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in rows]
