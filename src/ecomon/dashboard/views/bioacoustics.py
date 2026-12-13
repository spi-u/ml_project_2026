import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ecomon.alerting.engine import daily_weather, species_days
from ecomon.alerting.rules import absence_trace
from ecomon.bio.calibration import calibrate, fit_logistic, logit, sigmoid
from ecomon.dashboard import components as ui
from ecomon.storage import Storage

cfg, rules = ui.config()
mcfg = ui.models_config()["birdnet"]
path = ui.db_path()
rule = next((r for r in rules if r["kind"] == "absence"), None)
codes = [sp["code"] for sp in mcfg["species"]]

st.title("Биоакустика")
st.caption(
    "Виртуальный регистратор в Долине гейзеров. Клипы и оценки BirdNET настоящие, "
    "расписание пения синтетическое."
)

obs = ui.observations(path, "birds")
clips = ui.precomputed("birdnet_clips.csv")
if obs.empty or clips.empty:
    st.warning("Нет данных регистратора. Запустите `make demo`.")
    st.stop()

obs["day"] = pd.to_datetime(obs["ts"]).dt.tz_convert("UTC").dt.normalize()
alerts = ui.alerts(path)
absence = alerts[alerts["rule_id"] == rule["id"]] if not alerts.empty else alerts
days_on = obs[obs["variable"] == "recorder_clips"]["day"]

cols = st.columns(4)
cols[0].metric("Видов под наблюдением", len(codes))
cols[1].metric("Дней с записью", days_on.nunique())
cols[2].metric("Оповещений о пропаже", len(absence))
cols[3].metric("Порог p-значения", f"{rule['alpha']:g}")

st.subheader("Детекции по дням")
grid = obs[obs["variable"].isin(codes)].pivot_table(
    index="variable", columns="day", values="value", aggfunc="max"
)
all_days = pd.date_range(obs["day"].min(), obs["day"].max(), freq="1D")
grid = grid.reindex(index=codes, columns=all_days)
fig = go.Figure(
    go.Heatmap(
        z=grid.to_numpy(),
        x=grid.columns,
        y=[ui.name(c) for c in grid.index],
        colorscale=ui.BLUES,
        xgap=1,
        ygap=2,
        colorbar={"title": "клипов", "thickness": 10},
        hovertemplate="%{y}, %{x|%d.%m}: %{z} клипов с видом<extra></extra>",
    )
)
st.plotly_chart(ui.style_figure(fig, 260), use_container_width=True)
st.caption("Клипов за день выше порога вида. Пустые столбцы: регистратор не работал.")

st.subheader("Насколько странна тишина")
left, right = st.columns([1, 3])
default = codes.index(rule["variables"][0])
if not absence.empty:
    default = codes.index(absence["subject"].iloc[0])
code = left.selectbox("Вид", codes, index=default, format_func=ui.name)
with Storage(path, read_only=True) as storage:
    weather_ok = daily_weather(storage, rule, mcfg["site"], None)
    detected, valid, _ = species_days(storage, rule, mcfg["site"], code, weather_ok, None)
trace = absence_trace(detected, valid, rule["baseline"], rule["min_baseline_days"])
silent_now = int(trace["silent"].iloc[-1])
left.metric("Дней тишины", silent_now, help="подряд, только дни с пригодной погодой")
rate = trace["rate"].dropna()
left.metric("Доля дней с видом", f"{rate.iloc[-1]:.2f}" if len(rate) else "нет")

fig = go.Figure()
fig.add_scatter(
    x=trace.index,
    y=trace["p_value"],
    mode="lines+markers",
    line={"color": ui.LINE, "width": 2},
    marker={"size": 6},
    name="p-значение",
    hovertemplate="%{x|%d.%m}: p = %{y:.4f}<extra></extra>",
)
hits = trace[trace["detected"]]
fig.add_scatter(
    x=hits.index,
    y=[1.0] * len(hits),
    mode="markers",
    marker={"symbol": "line-ns-open", "size": 10, "color": ui.MUTED},
    name="вид услышан",
    hovertemplate="%{x|%d.%m}: вид услышан<extra></extra>",
)
fig.add_hline(
    y=rule["alpha"],
    line={"color": ui.SEVERITY_COLORS[rule["severity"]], "width": 1, "dash": "dot"},
    annotation_text=f"порог {rule['alpha']:g}",
    annotation_position="bottom left",
    annotation_font_color=ui.MUTED,
)
fig.update_yaxes(type="log", title="p-значение, лог. шкала", exponentformat="power")
fig.update_layout(legend={"orientation": "h", "y": -0.15})
right.plotly_chart(ui.style_figure(fig, 320), use_container_width=True)
st.caption(
    "p-значение: вероятность случайно не слышать вид столько дней подряд. "
    f"Дни с осадками больше {rule['max_precipitation']:g} мм или ветром больше "
    f"{rule['max_wind']:g} км/ч не считаются."
)

st.subheader("Калибровка порогов BirdNET")
table = calibrate(clips, codes, mcfg["target_precision"])
st.caption(
    f"Порог: уверенность, с которой детекция верна с вероятностью {mcfg['target_precision']}. "
    "Точность и полнота по 5-кратной кросс-валидации."
)
c1, c2 = st.columns([3, 2])
row = table.set_index("code").loc[code]
scores = clips["score_" + code]
own = clips["truth"] == code
rng = np.random.default_rng(0)
fig = go.Figure()
groups = [(own, "свой вид", ui.LINE, 1), (~own, "другие виды", ui.MUTED, 0)]
for mask, label, color, level in groups:
    fig.add_scatter(
        x=scores[mask],
        y=level + rng.uniform(-0.06, 0.06, mask.sum()),
        mode="markers",
        marker={"size": 8, "color": color, "opacity": 0.6, "line": {"width": 1, "color": "white"}},
        name=label,
        hovertemplate="уверенность %{x:.3f}<extra></extra>",
    )
a, b = fit_logistic(scores, own)
xs = np.linspace(0.001, 0.999, 200)
fig.add_scatter(
    x=xs,
    y=sigmoid(a + b * logit(xs)),
    mode="lines",
    line={"color": "#191919", "width": 2},
    name="вероятность, что верно",
)
if pd.notna(row["threshold"]):
    fig.add_vline(
        x=row["threshold"],
        line={"color": ui.SEVERITY_COLORS["warning"], "width": 1, "dash": "dot"},
        annotation_text=f"порог {row['threshold']:.2f}",
        annotation_position="bottom right",
        annotation_font_color=ui.MUTED,
    )
fig.update_xaxes(title="уверенность BirdNET, максимум по клипу", range=[0, 1])
fig.update_yaxes(title="", tickvals=[0, 0.5, 1], range=[-0.15, 1.15])
fig.update_layout(legend={"orientation": "h", "y": -0.25})
c1.plotly_chart(ui.style_figure(fig, 340), use_container_width=True)
shown = table.assign(name=table["code"].map(ui.name))[
    ["name", "threshold", "precision_cv", "recall_cv"]
]
c2.dataframe(
    shown,
    column_config={
        "name": "вид",
        "threshold": st.column_config.NumberColumn("порог", format="%.2f"),
        "precision_cv": st.column_config.NumberColumn("точность", format="%.2f"),
        "recall_cv": st.column_config.NumberColumn("полнота", format="%.2f"),
    },
    hide_index=True,
    use_container_width=True,
)

st.subheader("Клипы вида")
sample = clips[own].sort_values("score_" + code, ascending=False).head(3)
for clip in sample.itertuples():
    st.audio(clip.url)
    st.caption(
        f"уверенность {getattr(clip, 'score_' + code):.2f}, {clip.duration_s:.0f} с. "
        f"iNaturalist, наблюдение {clip.obs_id}. {clip.attribution}"
    )
