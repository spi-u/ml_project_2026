import html
import os

import numpy as np
import pandas as pd
import streamlit as st

from ecomon.config import load_config, load_models_config, load_rules, resolve
from ecomon.storage import Storage

SEVERITY_COLORS = {
    "critical": "#dc3c3d",
    "warning": "#fbb315",
    "info": "#7a7a7a",
    "ok": "#0aac23",
}
SEVERITY_LABELS = {
    "critical": "критично",
    "warning": "внимание",
    "info": "инфо",
    "ok": "без оповещений",
}
SEVERITY_RANK = {"ok": 0, "info": 1, "warning": 2, "critical": 3}

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
LINE = "#257de0"
# последовательная шкала одного оттенка: от фона к основному синему
BLUES = [[0, "#f3f7fc"], [0.5, "#86b6ec"], [1, "#0d4f9e"]]
# расходящаяся: холоднее синее, теплее красное, серая середина значит как обычно
DIVERGING = [[0, "#0d4f9e"], [0.25, "#86b6ec"], [0.5, "#efefef"], [0.75, "#f29a9a"], [1, "#a31d1e"]]


@st.cache_resource
def config():
    cfg = load_config()
    return cfg, load_rules(cfg)


@st.cache_resource
def models_config():
    return load_models_config()


def name(variable):
    cfg, _ = config()
    return cfg["names"].get(variable, variable)


def precomputed_dir():
    cfg, _ = config()
    return resolve(cfg["sample_dir"]) / "precomputed"


@st.cache_data
def precomputed(file_name):
    path = precomputed_dir() / file_name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def precomputed_arrays(file_name):
    path = precomputed_dir() / file_name
    if not path.exists():
        return {}
    with np.load(path) as data:
        return dict(data)


def db_path():
    cfg, _ = config()
    return os.environ.get("ECO_DB_PATH") or str(resolve(cfg["db_path"]))


def query(method, *args, **kwargs):
    path = db_path()
    if not os.path.exists(path):
        return pd.DataFrame()
    with Storage(path, read_only=True) as storage:
        return getattr(storage, method)(*args, **kwargs)


@st.cache_data(ttl=60)
def alerts(path):
    return query("list_alerts", limit=10000)


@st.cache_data(ttl=60)
def last_timestamps(path):
    return query("last_timestamps")


@st.cache_data(ttl=60)
def daily_series(path, site_id, variable):
    obs = query("load_observations", site_id=site_id, variable=variable)
    if obs.empty:
        return obs
    obs = obs.set_index("ts")["value"].resample("1D").mean()
    return obs.rename("value").reset_index()


@st.cache_data(ttl=60)
def observations(path, source, variable=None):
    return query("load_observations", source=source, variable=variable)


@st.cache_data(ttl=60)
def series_keys(path):
    return query("series_keys")


def message_details(message):
    # первые две строки это заголовок и точка, в таблицах они в своих колонках
    return "; ".join(message.split("\n")[2:])


def message_html(message):
    # для карточки хватает заголовка, точки и периода
    title, *fields = html.escape(message, quote=False).split("\n")
    values = dict(f.split(": ", 1) for f in fields if ": " in f)
    where = ", ".join(v for v in [values.get("Точка"), values.get("Период")] if v)
    return f"<b>{title}</b><br>{where}"


def worst_severity(site_alerts):
    if site_alerts.empty:
        return "ok"
    return max(site_alerts["severity"], key=SEVERITY_RANK.get)


def style_figure(fig, height):
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": TEXT, "size": 13},
        hoverlabel={"bgcolor": "white"},
    )
    fig.update_xaxes(gridcolor=GRID, linecolor="#c2c2c2", tickfont={"color": MUTED})
    fig.update_yaxes(gridcolor=GRID, linecolor="#c2c2c2", tickfont={"color": MUTED})
    return fig
