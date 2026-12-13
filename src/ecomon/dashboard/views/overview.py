import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ecomon.dashboard import components as ui

# архив спутника по воде идет с 2003 года, в сводку берем только последние полгода
RECENT_DAYS = 180

cfg, rules = ui.config()
path = ui.db_path()
all_alerts = ui.alerts(path)
last = ui.last_timestamps(path)

st.title("Экомонитор Камчатки")
if last.empty:
    st.warning("В базе нет данных. Запустите `make demo`.")
    st.stop()

period_end = pd.Timestamp(last["last_ts"].max()).tz_convert("UTC")
cutoff = period_end - pd.Timedelta(days=RECENT_DAYS)
alerts = all_alerts[all_alerts["end_ts"] >= cutoff] if not all_alerts.empty else all_alerts
st.caption(f"Данные по {period_end:%d.%m.%Y}, оповещения за последние {RECENT_DAYS} дней")

counts = alerts["severity"].value_counts() if not alerts.empty else pd.Series(dtype=int)
cols = st.columns(4)
cols[0].metric("Критично", int(counts.get("critical", 0)))
cols[1].metric("Внимание", int(counts.get("warning", 0)))
cols[2].metric("Инфо", int(counts.get("info", 0)))
cols[3].metric("Точек наблюдения", len(cfg["sites"]))

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("Точки наблюдения")
    rows = []
    for site in cfg["sites"]:
        site_alerts = alerts[alerts["site_id"] == site["id"]] if not alerts.empty else alerts
        level = ui.worst_severity(site_alerts)
        rows.append(
            {
                "name": site["name"],
                "lat": site["lat"],
                "lon": site["lon"],
                "level": ui.SEVERITY_LABELS[level],
                "alerts": len(site_alerts),
            }
        )
    sites = pd.DataFrame(rows)
    fig = px.scatter_geo(
        sites,
        lat="lat",
        lon="lon",
        color="level",
        text="name",
        hover_data={"alerts": True, "lat": False, "lon": False, "level": True},
        color_discrete_map={ui.SEVERITY_LABELS[k]: v for k, v in ui.SEVERITY_COLORS.items()},
        projection="mercator",
    )
    fig.update_geos(
        resolution=50,
        lataxis_range=[50.8, 57.6],
        lonaxis_range=[148.5, 170.5],
        showland=True,
        landcolor="#eeeeea",
        showocean=True,
        oceancolor="#e3eef7",
        coastlinecolor="#9c9c9c",
        showcountries=False,
        showframe=False,
    )
    fig.update_traces(
        marker={"size": 14, "line": {"width": 2, "color": "white"}}, textposition="middle right"
    )
    # петропавловск и халактырский пляж в 13 км друг от друга, подписи иначе налезают
    for trace in fig.data:
        trace.textposition = [
            "middle left" if name.startswith("Петропавловск") else "middle right"
            for name in trace.text
        ]
    fig.update_layout(legend={"title": "", "orientation": "h", "y": -0.02})
    st.plotly_chart(ui.style_figure(fig, 460), use_container_width=True)

with right:
    st.subheader("Последние оповещения")
    if alerts.empty:
        st.info("Оповещений нет")
    else:
        recent = alerts.sort_values("start_ts", ascending=False).head(8)
        for row in recent.itertuples():
            label = ui.SEVERITY_LABELS[row.severity].capitalize()
            color = ui.SEVERITY_COLORS[row.severity]
            st.markdown(
                f"<div style='border-left:4px solid {color};padding:2px 10px;margin-bottom:10px'>"
                f"<span style='color:{ui.MUTED}'>{label}</span><br>{ui.message_html(row.message)}"
                "</div>",
                unsafe_allow_html=True,
            )

st.subheader("Ряд по точке")
keys = ui.series_keys(path)
c1, c2 = st.columns(2)
site_names = {s["id"]: s["name"] for s in cfg["sites"]}
site_ids = sorted(keys["site_id"].unique())
worst = alerts.sort_values("severity", key=lambda c: c.map(ui.SEVERITY_RANK)).tail(1)
first = site_ids.index(worst["site_id"].iloc[0]) if not worst.empty else 0
site_id = c1.selectbox("Точка", site_ids, index=first, format_func=lambda s: site_names.get(s, s))
variables = sorted(keys[keys["site_id"] == site_id]["variable"].unique())
default = variables.index("pm2_5") if "pm2_5" in variables else 0
variable = c2.selectbox("Показатель", variables, index=default, format_func=ui.name)

series = ui.daily_series(path, site_id, variable)
fig = go.Figure()
fig.add_scatter(
    x=series["ts"],
    y=series["value"],
    mode="lines",
    line={"color": ui.LINE, "width": 2},
    name="среднее за сутки",
    hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}<extra></extra>",
)
for rule in rules:
    if rule["kind"] == "threshold" and rule.get("variable") == variable and rule["resample"]:
        fig.add_hline(
            y=rule["value"],
            line={"color": ui.SEVERITY_COLORS[rule["severity"]], "width": 1, "dash": "dot"},
            annotation_text=f"порог {rule['value']:g}",
            annotation_font_color=ui.MUTED,
            annotation_position="top left",
        )
if not all_alerts.empty:
    episodes = all_alerts[(all_alerts["site_id"] == site_id) & (all_alerts["subject"] == variable)]
    for row in episodes.itertuples():
        fig.add_vrect(
            x0=row.start_ts,
            x1=row.end_ts + pd.Timedelta("1D"),
            fillcolor=ui.SEVERITY_COLORS[row.severity],
            opacity=0.15,
            line_width=0,
        )
fig.update_layout(showlegend=False, yaxis_title=ui.name(variable))
st.plotly_chart(ui.style_figure(fig, 360), use_container_width=True)
st.caption("Пунктир: порог правила. Заливка: эпизод оповещения.")

with st.expander("Все оповещения"):
    if not all_alerts.empty:
        st.caption("Фильтры и выгрузка на странице Журнал")
        table = pd.DataFrame(
            {
                "уровень": all_alerts["severity"].map(ui.SEVERITY_LABELS),
                "начало": all_alerts["start_ts"].dt.strftime("%d.%m.%Y"),
                "точка": all_alerts["site_id"].map(lambda s: site_names.get(s, s)),
                "оповещение": all_alerts["message"].str.split("\n").str[0],
                "подробности": all_alerts["message"].map(ui.message_details),
            }
        )
        st.dataframe(table, hide_index=True, use_container_width=True)
