import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ecomon.dashboard import components as ui

cfg, rules = ui.config()
path = ui.db_path()

st.title("Погода и воздух")
st.caption(
    "Open-Meteo по часам. Воздух это расчет модели CAMS, а не замеры станций. "
    "PM сравнивается с нормами ВОЗ за сутки, SO2 по каждому часу."
)

air = ui.observations(path, "air")
weather = ui.observations(path, "weather")
if air.empty and weather.empty:
    st.warning("Нет погоды и воздуха в базе. Запустите `make demo`.")
    st.stop()

site_names = {s["id"]: s["name"] for s in cfg["sites"]}
sites = sorted(set(air["site_id"]) | set(weather["site_id"]))
default = sites.index("klyuchi") if "klyuchi" in sites else 0
site_id = st.selectbox("Точка", sites, index=default, format_func=lambda s: site_names.get(s, s))


def daily(obs, variable, how):
    s = obs[obs["variable"] == variable].set_index("ts")["value"]
    if s.empty:
        return s
    r = s.resample("1D")
    return r.sum(min_count=1) if how == "sum" else r.agg(how)


def thresholds(variable):
    return [r for r in rules if r["kind"] == "threshold" and r.get("variable") == variable]


site_air = air[air["site_id"] == site_id]
site_weather = weather[weather["site_id"] == site_id]
alerts = ui.alerts(path)
site_alerts = (
    alerts[(alerts["site_id"] == site_id) & alerts["rule_id"].isin([r["id"] for r in rules])]
    if not alerts.empty
    else alerts
)

pm25 = daily(site_air, "pm2_5", "mean")
cols = st.columns(4)
if pm25.empty:
    cols[0].metric("PM2.5 за сутки, максимум", "нет данных")
else:
    who = next((r["value"] for r in thresholds("pm2_5") if r["severity"] == "warning"), 15)
    cols[0].metric("PM2.5 за сутки, максимум", f"{pm25.max():.0f} мкг/м3")
    cols[1].metric(
        f"Дней выше нормы ВОЗ {who:g}",
        f"{int((pm25 > who).sum())} из {int(pm25.notna().sum())}",
    )
rain = daily(site_weather, "precipitation", "sum")
cols[2].metric("Осадки за период", f"{rain.sum():.0f} мм" if not rain.empty else "нет данных")
sent = site_alerts["delivery"].isin(["sent", "digest"]).sum() if not site_alerts.empty else 0
cols[3].metric("Оповещений отправлено", int(sent), help="подробности на странице Журнал")

if not site_air.empty:
    st.subheader("Воздух по суткам")
    air_rows = [
        ("pm2_5", "mean", "PM2.5, среднее за сутки"),
        ("pm10", "mean", "PM10, среднее за сутки"),
        ("sulphur_dioxide", "max", "SO2, максимум часа за сутки"),
    ]
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=[title for _, _, title in air_rows],
    )
    for i, (variable, how, _) in enumerate(air_rows, start=1):
        s = daily(site_air, variable, how)
        fig.add_scatter(
            x=s.index,
            y=s.values,
            mode="lines",
            line={"color": ui.LINE, "width": 2},
            hovertemplate="%{x|%Y-%m-%d}: %{y:.1f} мкг/м3<extra></extra>",
            row=i,
            col=1,
        )
        for rule in thresholds(variable):
            fig.add_hline(
                y=rule["value"],
                line={"color": ui.SEVERITY_COLORS[rule["severity"]], "width": 1, "dash": "dot"},
                annotation_text=f"{ui.SEVERITY_LABELS[rule['severity']]} {rule['value']:g}",
                annotation_font_color=ui.MUTED,
                annotation_position="top left",
                row=i,
                col=1,
            )
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text="мкг/м3", rangemode="tozero")
    st.plotly_chart(ui.style_figure(fig, 620), use_container_width=True)
    st.caption("Пунктир: пороги правил, цвет по уровню оповещения.")

if not site_weather.empty:
    st.subheader("Погода по суткам")
    rows = [
        ("temperature_2m", "mean", "температура, среднее за сутки, C"),
        ("precipitation", "sum", "осадки за сутки, мм"),
        ("wind_speed_10m", "mean", "ветер, среднее за сутки, км/ч"),
    ]
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=[title for _, _, title in rows],
    )
    for i, (variable, how, _) in enumerate(rows, start=1):
        s = daily(site_weather, variable, how)
        trace = go.Bar if variable == "precipitation" else go.Scatter
        style = {"marker": {"color": ui.LINE}} if trace is go.Bar else {"line": {"color": ui.LINE}}
        fig.add_trace(
            trace(
                x=s.index,
                y=s.values,
                hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}<extra></extra>",
                **style,
            ),
            row=i,
            col=1,
        )
    fig.update_layout(showlegend=False)
    st.plotly_chart(ui.style_figure(fig, 560), use_container_width=True)
    if site_id == "geyser_valley":
        st.caption(
            "Дни с дождем больше 5 мм или ветром больше 20 км/ч правило пропажи вида не считает."
        )

with st.expander("Последние часы"):
    last = pd.concat([site_air, site_weather]).sort_values("ts").tail(48)
    last = last.assign(variable=last["variable"].map(ui.name))
    st.dataframe(
        last[["ts", "variable", "value", "unit"]], hide_index=True, use_container_width=True
    )
