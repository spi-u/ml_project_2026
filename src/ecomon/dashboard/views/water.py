import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ecomon.alerting.rules import season_band
from ecomon.dashboard import components as ui

# одна зеленая шкала для хлорофилла: от светлого к темному
GREENS = [[0, "#eef6ec"], [0.5, "#74b77a"], [1, "#145a2a"]]
CLOUD = "#d5dae1"
LAND = "#f1efe8"

cfg, rules = ui.config()
path = ui.db_path()
replay = cfg["replay"]
rule = next(r for r in rules if r["kind"] == "seasonal_zscore")
site_name = cfg["site_by_id"][replay["site"]]["name"]

st.title("Вода")
st.caption(
    f"{site_name}, осень 2020 года. Хлорофилл по спутнику MODIS Aqua, медиана по прибрежной "
    "полосе за день. Правило отмечает необычный для этих недель цвет воды."
)

obs = ui.observations(path, rule["source"], rule["variable"])
if obs.empty:
    st.warning("Нет ряда хлорофилла. Запустите `make demo`.")
    st.stop()

obs = obs[obs["confidence"] >= rule["min_confidence"]]
series = pd.Series(obs["value"].to_numpy(), index=pd.DatetimeIndex(obs["ts"]).tz_convert("UTC"))
lo = pd.Timestamp(replay["start"], tz="UTC")
hi = pd.Timestamp(replay["end"], tz="UTC")
alerts = ui.alerts(path)
alerts = alerts[alerts["rule_id"] == rule["id"]] if not alerts.empty else alerts
window = (
    alerts[(alerts["start_ts"] >= lo) & (alerts["start_ts"] <= hi)] if not alerts.empty else alerts
)
events = {pd.Timestamp(d, tz="UTC"): text for d, text in replay["events"].items()}

season = series[(series.index >= lo) & (series.index <= hi)]
days = pd.date_range(lo, hi, freq="D")
band = season_band(series, days, rule["season_window"], rule["min_years"])

first = window.sort_values("start_ts").iloc[0] if not window.empty else None
cols = st.columns(4)
if first is None:
    cols[0].metric("Первое оповещение", "нет")
else:
    start = first["start_ts"].tz_convert("UTC").normalize()
    cols[0].metric("Первое оповещение", f"{start:%d.%m.%Y}")
    for col, (day, text) in zip(cols[1:3], events.items(), strict=False):
        help_text = f"{day:%d.%m.%Y}, столько дней прошло после первого оповещения"
        col.metric(text.capitalize(), f"через {(day - start).days} дн.", help=help_text)
    norm = band["median"].get(start)
    cols[3].metric(
        "Хлорофилл в тот день",
        f"{first['value']:.1f} мг/м3",
        delta=f"норма {norm:.1f}" if pd.notna(norm) else None,
        delta_color="off",
    )

st.subheader("Хлорофилл против нормы этих недель")
fig = go.Figure()
fig.add_scatter(x=days, y=band["high"], mode="lines", line={"width": 0}, hoverinfo="skip")
fig.add_scatter(
    x=days,
    y=band["low"],
    mode="lines",
    line={"width": 0},
    fill="tonexty",
    fillcolor="rgba(37,125,224,0.15)",
    name="обычно: 10-90 процентов прошлых лет",
    hoverinfo="skip",
)
fig.add_scatter(
    x=days,
    y=band["median"],
    mode="lines",
    line={"color": ui.MUTED, "width": 1, "dash": "dot"},
    name="медиана прошлых лет",
    hovertemplate="%{x|%d.%m}: норма %{y:.1f}<extra></extra>",
)
flagged = np.zeros(len(season), dtype=bool)
for row in window.itertuples():
    flagged |= (season.index >= row.start_ts) & (season.index <= row.end_ts)
for mask, color, label in [
    (~flagged, ui.LINE, "2020, ясные дни"),
    (flagged, ui.SEVERITY_COLORS[rule["severity"]], "2020, эпизод оповещения"),
]:
    fig.add_scatter(
        x=season.index[mask],
        y=season[mask],
        mode="markers",
        marker={"size": 9, "color": color, "line": {"width": 1.5, "color": "white"}},
        name=label,
        hovertemplate="%{x|%d.%m.%Y}: %{y:.1f} мг/м3<extra></extra>",
    )
# события близко по времени, поэтому подписи лесенкой
for i, (day, text) in enumerate(events.items()):
    fig.add_vline(x=day, line={"color": ui.TEXT, "width": 1, "dash": "dash"})
    fig.add_annotation(
        x=day,
        y=1 - 0.07 * i,
        yref="paper",
        text=text,
        showarrow=False,
        xanchor="left",
        yanchor="top",
        xshift=4,
        font={"color": ui.MUTED, "size": 12},
    )
ticks = [0.3, 1, 3, 10, 30, 100]
fig.update_yaxes(
    type="log", title="хлорофилл, мг/м3", tickvals=ticks, ticktext=[f"{v:g}" for v in ticks]
)
fig.update_layout(legend={"orientation": "h", "y": -0.12, "x": 0}, showlegend=True)
fig.data[0].showlegend = False
st.plotly_chart(ui.style_figure(fig, 420), use_container_width=True)
st.caption(
    f"Норма: те же дни плюс минус {rule['season_window']} в прошлые годы. Дни, где ясного "
    f"моря меньше {rule['min_confidence'] * 100:.0f} процентов, пропущены."
)

st.subheader("Карты хлорофилла")
maps = ui.precomputed("chlorophyll_maps.csv")
if maps.empty:
    st.info("Нет карт. Запустите `make chlorophyll`.")
else:
    maps["time"] = pd.to_datetime(maps["time"])
    # море это точки, где значение было хоть на одной карте, остальное суша
    sea = maps.groupby(["lat", "lon"])["chlorophyll"].transform(lambda v: v.notna().any())
    titles = [f"{pd.Timestamp(d):%d.%m.%Y}<br>{t}" for d, t in replay["maps"].items()]
    grid = make_subplots(rows=1, cols=len(titles), subplot_titles=titles, horizontal_spacing=0.02)
    for i, day in enumerate(replay["maps"], start=1):
        frame = maps[maps["time"] == pd.Timestamp(day)]
        cloud = frame.assign(v=np.where(sea[frame.index] & frame["chlorophyll"].isna(), 1, np.nan))
        grid.add_heatmap(
            x=cloud["lon"],
            y=cloud["lat"],
            z=cloud["v"],
            colorscale=[[0, CLOUD], [1, CLOUD]],
            showscale=False,
            hoverinfo="skip",
            row=1,
            col=i,
        )
        grid.add_heatmap(
            x=frame["lon"],
            y=frame["lat"],
            z=np.log10(frame["chlorophyll"]),
            customdata=frame["chlorophyll"],
            coloraxis="coloraxis",
            hovertemplate="%{y:.2f} N %{x:.2f} E: %{customdata:.1f} мг/м3<extra></extra>",
            row=1,
            col=i,
        )
        # градус долготы на этой широте короче градуса широты
        grid.update_yaxes(scaleanchor=f"x{i}", scaleratio=1.66, row=1, col=i)
    ticks = [0.3, 1, 3, 10, 30]
    colorbar = {
        "title": "мг/м3",
        "tickvals": np.log10(ticks),
        "ticktext": [f"{v:g}" for v in ticks],
    }
    grid.update_xaxes(showticklabels=False, showgrid=False)
    grid.update_yaxes(showticklabels=False, showgrid=False)
    ui.style_figure(grid, 330)
    grid.update_layout(
        coloraxis={
            "colorscale": GREENS,
            "cmin": np.log10(ticks[0]),
            "cmax": np.log10(ticks[-1]),
            "colorbar": colorbar,
        },
        plot_bgcolor=LAND,
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
    )
    st.plotly_chart(grid, use_container_width=True, config={"displayModeBar": False})
    st.caption("Серое: облака, спутник воду не видит. Бежевое: суша. Пиксель около 4 км.")

st.subheader("Как подобраны пороги")
evaluation = ui.precomputed("water_rule_eval.csv")
if not evaluation.empty:
    leads = {f"lead_{d}": f"раньше {pd.Timestamp(d):%d.%m}, дн." for d in replay["events"]}
    # другие доли облаков дают почти ту же таблицу, показываем долю из правила
    table = evaluation[evaluation["min_share"] == rule["min_confidence"]].drop(columns="min_share")
    floor = rule["min_value"] or 0
    chosen = (table["z"] == rule["z"]) & (table["min_value"] == floor)
    current = table[chosen]
    # лет проверено везде одинаково, оно есть в подписи
    table = table.assign(first_alert=table["first_alert"].fillna("пропуск")).drop(columns="years")
    table.insert(0, "chosen", chosen)
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "chosen": st.column_config.CheckboxColumn("в правиле"),
            "z": "порог z",
            "min_value": st.column_config.NumberColumn("не меньше, мг/м3", format="%g"),
            "episodes_per_year": st.column_config.NumberColumn("эпизодов в год", format="%.2f"),
            "years_with_alarm": "лет с оповещением",
            "first_alert": "первое оповещение 2020",
            **leads,
        },
    )
    if not current.empty:
        row = current.iloc[0]
        st.caption(
            f"В правиле z = {rule['z']:g} и не меньше {floor:g} мг/м3: "
            f"{row['episodes_per_year']:.2f} эпизода в год в другие годы, "
            f"{row['years_with_alarm']} лет из {row['years']}. "
            "В основном это сильные осенние цветения."
        )
