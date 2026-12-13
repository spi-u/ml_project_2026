import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ecomon.dashboard import components as ui

CLOUD = "#d5dae1"
OUTLINE = "#191919"
VELIKAN = (54.4303, 160.1389)
# шкалы карт симметричны вокруг нуля, чтобы серый всегда значил как обычно
NORM_LIMIT = 8
Z_LIMIT = 6
# размеры пятна по возрастанию, один синий оттенок от светлого к темному
SIZE_COLORS = ["#84b9f3", "#257de0", "#0d4f9e"]

cfg, rules = ui.config()
path = ui.db_path()
rule = next(r for r in rules if r["source"] == "thermal")
src = cfg["source_by_id"][rule["source"]]
events = {pd.Timestamp(d, tz="UTC"): text for d, text in src["events"].items()}

st.title("Термальные поля")
st.caption(
    "Долина гейзеров, температура поверхности по снимкам Landsat с 1999 года, пиксель "
    "около 100 м. Правило ищет участки, где тепло отклонилось от нормы в двух ясных "
    "снимках подряд."
)

obs = ui.observations(path, rule["source"], rule["variable"])
maps = ui.precomputed_arrays("thermal_maps.npz")
evaluation = ui.precomputed("thermal_rule_eval.csv")
power = ui.precomputed("thermal_power.csv")
if obs.empty or not maps or evaluation.empty or power.empty:
    st.warning("Нет ряда, карт или оценки. Запустите `make thermal evaluate-thermal demo`.")
    st.stop()

alerts = ui.alerts(path)
alerts = alerts[alerts["rule_id"] == rule["id"]] if not alerts.empty else alerts
same = (evaluation["z"] == src["pixel_z"]) & (evaluation["min_area"] == rule["value"])
chosen = same & (evaluation["max_noisy_share"] == src["max_noisy_share"])
if not chosen.any():
    st.warning("Пороги в конфиге изменились. Пересчитайте оценку: `make evaluate-thermal`.")
    st.stop()
current = evaluation[chosen].iloc[0]
probe = power[(power["size_ha"].round() == 7) & (power["warming"] == 10)].set_index("season")

cols = st.columns(4)
cols[0].metric(
    "Ясных снимков в ряду",
    len(obs),
    help=(f"с {obs['ts'].min():%d.%m.%Y} по {obs['ts'].max():%d.%m.%Y}"),
)
cols[1].metric(
    "Ложных оповещений в год",
    f"{current['episodes_per_year']:g}",
    help=(
        f"на архиве за {current['years']} лет. Пороги подобраны на нем же, "
        "реально стоит ждать около одного раза в 10 лет"
    ),
)
cols[2].metric(
    "Пятно 7 га, теплее на 10 градусов",
    f"{probe.loc['зима', 'detected'] * 100:.0f} из 100",
    delta=f"за {probe.loc['зима', 'median_delay']:.0f} дн.",
    delta_color="off",
    delta_arrow="off",
    help=(
        "зимой, медиана задержки. Летом "
        f"{probe.loc['лето', 'detected'] * 100:.0f} из 100 за "
        f"{probe.loc['лето', 'median_delay']:.0f} дн."
    ),
)
cols[3].metric(
    "Оползни 2007 и 2014",
    "не видны",
    help="оползень уже теплового пикселя",
)

lat, lon = maps["lat"], maps["lon"]
outline = {
    "x": lon,
    "y": lat,
    "z": maps["mask"].astype(int),
    "contours": {"start": 0.5, "end": 0.5, "coloring": "none"},
    "line": {"color": OUTLINE, "width": 1},
    "showscale": False,
    "hoverinfo": "skip",
}


def add_landmark(fig, row=None, col=None, label=True):
    fig.add_scatter(
        x=[VELIKAN[1]],
        y=[VELIKAN[0]],
        mode="markers+text" if label else "markers",
        marker={"size": 9, "color": "white", "line": {"width": 2, "color": OUTLINE}},
        text=["гейзер Великан"],
        textposition="middle right",
        textfont={"color": OUTLINE},
        hoverinfo="skip",
        showlegend=False,
        row=row,
        col=col,
    )


st.subheader("Где тепло в долине")
left, right = st.columns([3, 2], gap="large")
with left:
    fig = go.Figure()
    fig.add_heatmap(
        x=lon,
        y=lat,
        z=maps["winter"],
        colorscale=ui.DIVERGING,
        zmin=-NORM_LIMIT,
        zmax=NORM_LIMIT,
        colorbar={"title": "градусов"},
        hovertemplate="%{y:.3f} N %{x:.3f} E: %{z:+.1f} градуса<extra></extra>",
    )
    fig.add_contour(**outline)
    add_landmark(fig)
    # градус долготы на этой широте короче градуса широты
    fig.update_yaxes(scaleanchor="x", scaleratio=1.72, showgrid=False)
    fig.update_xaxes(showgrid=False)
    fig.update_layout(showlegend=False)
    st.plotly_chart(ui.style_figure(fig, 460), use_container_width=True)
with right:
    st.markdown(
        "Насколько пиксель зимой теплее остального окна, медиана по зимам до 2007 года. "
        f"Черный контур: долина, {maps['mask'].sum() * 0.81:.0f} га. Правило смотрит "
        "только внутри него."
    )

st.subheader("Площадь с измененным теплом")
series = obs.set_index("ts").sort_index()
flagged = np.zeros(len(series), dtype=bool)
for row in alerts.itertuples():
    flagged |= (series.index >= row.start_ts) & (series.index <= row.end_ts)
fig = go.Figure()
for mask, color, label in [
    (~flagged, ui.LINE, "ясный снимок"),
    (flagged, ui.SEVERITY_COLORS[rule["severity"]], "эпизод оповещения"),
]:
    if not mask.any():
        continue
    part = series[mask]
    fig.add_scatter(
        x=part.index,
        y=part["value"],
        customdata=part["confidence"] * 100,
        mode="markers",
        marker={"size": 8, "color": color, "line": {"width": 1.5, "color": "white"}},
        name=label,
        hovertemplate="%{x|%d.%m.%Y}: %{y:.1f} га, ясно %{customdata:.0f} процентов окна"
        "<extra></extra>",
    )
fig.add_hline(y=rule["value"], line={"color": ui.MUTED, "width": 1, "dash": "dot"})
fig.add_annotation(
    x=1,
    xref="paper",
    y=rule["value"],
    text=f"порог {rule['value']:g} га",
    showarrow=False,
    xanchor="right",
    yanchor="bottom",
    font={"color": ui.MUTED, "size": 12},
)
for day, text in events.items():
    fig.add_vline(x=day, line={"color": ui.TEXT, "width": 1, "dash": "dash"})
    fig.add_annotation(
        x=day,
        y=1,
        yref="paper",
        text=text,
        showarrow=False,
        xanchor="left",
        yanchor="top",
        xshift=4,
        font={"color": ui.MUTED, "size": 12},
    )
top = max(rule["value"] * 2, series["value"].max() * 1.2)
fig.update_yaxes(title="га", range=[-0.2, top])
fig.update_layout(showlegend=bool(flagged.any()))
st.plotly_chart(ui.style_figure(fig, 340), use_container_width=True)
st.caption(
    f"Оповещений в демо: {alerts['alert_id'].nunique() if not alerts.empty else 0}. "
    f"Пиксель изменился, если z по модулю больше {src['pixel_z']:g} в двух ясных снимках подряд. "
    f"Оповещение, если таких пикселей больше чем на {rule['value']:g} га."
)

st.subheader("Карты отклонения от нормы")
titles = [
    f"{pd.Timestamp(day):%d.%m.%Y}<br>{label}{', отброшен' if noisy else ''}"
    for day, label, noisy in zip(maps["dates"], src["maps"].values(), maps["noisy"], strict=True)
]
grid = make_subplots(rows=1, cols=len(titles), subplot_titles=titles, horizontal_spacing=0.02)
for i, z in enumerate(maps["z"], start=1):
    grid.add_heatmap(
        x=lon,
        y=lat,
        z=np.where(np.isnan(z), 1, np.nan),
        colorscale=[[0, CLOUD], [1, CLOUD]],
        showscale=False,
        hoverinfo="skip",
        row=1,
        col=i,
    )
    grid.add_heatmap(
        x=lon,
        y=lat,
        z=z,
        coloraxis="coloraxis",
        hovertemplate="%{y:.3f} N %{x:.3f} E: z %{z:+.1f}<extra></extra>",
        row=1,
        col=i,
    )
    grid.add_contour(**outline, row=1, col=i)
    add_landmark(grid, row=1, col=i, label=False)
    grid.update_yaxes(scaleanchor=f"x{i}", scaleratio=1.72, row=1, col=i)
grid.update_xaxes(showticklabels=False, showgrid=False)
grid.update_yaxes(showticklabels=False, showgrid=False)
ui.style_figure(grid, 330)
grid.update_layout(
    coloraxis={
        "colorscale": ui.DIVERGING,
        "cmin": -Z_LIMIT,
        "cmax": Z_LIMIT,
        "colorbar": {"title": "z"},
    },
    margin={"l": 10, "r": 10, "t": 60, "b": 10},
    showlegend=False,
)
st.plotly_chart(grid, use_container_width=True, config={"displayModeBar": False})
st.caption(
    "z: отклонение пикселя от нормы тех же недель прошлых лет. Серое: облака. "
    "Июнь 2024 отброшен: поздний снег на плато, за порогом сразу большая часть долины."
)

st.subheader("Как подобраны пороги")
st.markdown(
    "Событий в долине за архив не было, поэтому любое оповещение считается ложным. "
    "Для чувствительности в настоящие снимки добавляли теплое пятно."
)
left, right = st.columns([1, 1], gap="large")
with left:
    table = evaluation.assign(chosen=chosen, gate=evaluation["max_noisy_share"] < 1)
    table = table[["chosen", "gate", "z", "min_area", "episodes_per_year", "years_with_alarm"]]
    table = table.sort_values(["gate", "z", "min_area"], ascending=[False, True, True])
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "chosen": st.column_config.CheckboxColumn("в правиле"),
            "gate": st.column_config.CheckboxColumn("фильтр снимков"),
            "z": "порог z",
            "min_area": st.column_config.NumberColumn("больше, га", format="%g"),
            "episodes_per_year": st.column_config.NumberColumn("ложных в год", format="%.2f"),
            "years_with_alarm": "лет с оповещением",
        },
    )
    off = evaluation[same & (evaluation["max_noisy_share"] == 1)].iloc[0]
    st.caption(f"Без фильтра испорченных снимков {off['episodes_per_year']:.2f} ложных в год.")
with right:
    fig = make_subplots(rows=1, cols=2, subplot_titles=["зима", "лето"], shared_yaxes=True)
    for i, season in enumerate(["зима", "лето"], start=1):
        part = power[power["season"] == season]
        for color, (size, rows) in zip(SIZE_COLORS, part.groupby("size_ha"), strict=True):
            fig.add_scatter(
                x=rows["warming"],
                y=rows["detected"] * 100,
                customdata=rows["median_delay"],
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 8, "color": color, "line": {"width": 1.5, "color": "white"}},
                name=f"{size:g} га",
                legendgroup=f"{size:g}",
                showlegend=i == 1,
                hovertemplate=f"{size:g} га, теплее на %{{x}} градусов: "
                "%{y:.0f} из 100, медиана %{customdata:.0f} дн.<extra></extra>",
                row=1,
                col=i,
            )
    fig.update_xaxes(title="теплее на, градусов", tickvals=sorted(power["warming"].unique()))
    fig.update_yaxes(title="замечено из 100", range=[0, 100], row=1, col=1)
    fig.update_layout(legend={"orientation": "h", "y": -0.25, "x": 0, "title": "пятно"})
    st.plotly_chart(
        ui.style_figure(fig, 360), use_container_width=True, config={"displayModeBar": False}
    )
st.caption("Пятно теплее на 3 градуса правило не видит: разброс пикселя по годам того же порядка.")
