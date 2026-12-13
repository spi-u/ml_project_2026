import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ecomon.bio.camera import confusion, filter_curve, funnel, review_queue, triage
from ecomon.dashboard import components as ui

scfg = ui.models_config()["speciesnet"]
NO_ANSWER = {"": "нет животного", "blank": "пусто", "no cv result": "не узнал"}


def answer(species):
    species = species if isinstance(species, str) else ""
    return NO_ANSWER.get(species, species)


STATUS_COLORS = {"отсеян": "#c2c2c2", "на проверку": "#86b6ec", "принят": ui.LINE}

st.title("Фотоловушки")
st.caption(
    "SpeciesNet отсеивает пустые кадры, уверенные виды принимает сам, остальное отдает "
    "человеку. Проверка на кадрах Caltech Camera Traps."
)

lila = ui.precomputed("speciesnet_lila.csv")
kam = ui.precomputed("speciesnet_kamchatka.csv")
if lila.empty:
    st.warning("Нет результатов SpeciesNet. Запустите `make parse-speciesnet`.")
    st.stop()
gallery = ui.precomputed_dir() / "gallery"

left, right = st.columns(2)
det_threshold = left.slider(
    "Порог детектора животного",
    0.05,
    0.95,
    float(scfg["detector_threshold"]),
    0.05,
    help="ниже порога кадр считается пустым и в работу не идет",
)
accept_score = right.slider(
    "Порог автоматического принятия вида",
    0.5,
    0.99,
    float(scfg["accept_score"]),
    0.01,
    help="вид с такой уверенностью принимается без человека",
)

f = funnel(lila, det_threshold, accept_score, scfg["seconds_per_frame"], scfg["season_frames"])
cols = st.columns(4)
cols[0].metric("Кадров в проверке", f["frames"], help=f"из них с животными {f['animals']}")
cols[1].metric("Отсеяно как пустые", f"{f['dropped'] / f['frames']:.0%}")
cols[2].metric("Уходит человеку", f"{f['review_share']:.0%}")
cols[3].metric("Пропущено животных", f["missed_animals"], help="животное было, но кадр отсеян")

st.subheader("Куда попадают кадры")
t = triage(lila, det_threshold, accept_score)
t["group"] = np.where(t["is_animal"], "с животным", "пустые")
counts = t.groupby(["group", "status"]).size().unstack(fill_value=0)
fig = go.Figure()
for status, color in STATUS_COLORS.items():
    values = counts[status] if status in counts else pd.Series(0, index=counts.index)
    fig.add_bar(
        y=counts.index,
        x=values,
        name=status,
        orientation="h",
        marker={"color": color, "line": {"color": "white", "width": 2}},
        hovertemplate="%{y}, " + status + ": %{x} кадров<extra></extra>",
    )
fig.update_layout(barmode="stack", legend={"orientation": "h", "y": -0.25}, bargap=0.35)
fig.update_xaxes(title="кадров")
st.plotly_chart(ui.style_figure(fig, 220), use_container_width=True)
season = f"{scfg['season_frames']:,}".replace(",", " ")
note = (
    f"Сезон сети, {season} кадров: вручную {f['season_hours_full']:.0f} ч, "
    f"с моделью {f['season_hours_model']:.0f} ч."
)
timing_path = ui.precomputed_dir() / "speciesnet_timing.json"
if timing_path.exists():
    timing = json.loads(timing_path.read_text())
    per_frame = timing["lila_s"] / timing["lila_frames"]
    note += f" Модель на CPU: {per_frame:.1f} с на кадр."
st.caption(note)

st.subheader("Порог детектора")
curve = filter_curve(lila, np.round(np.arange(0.05, 0.96, 0.05), 2))
fig = go.Figure()
fig.add_scatter(
    x=curve["threshold"],
    y=curve["filtered_share"],
    mode="lines+markers",
    name="отсеяно кадров",
    line={"color": ui.LINE, "width": 2},
    marker={"size": 6},
    hovertemplate="порог %{x}: отсеяно %{y:.0%}<extra></extra>",
)
fig.add_scatter(
    x=curve["threshold"],
    y=curve["recall"],
    mode="lines+markers",
    name="найдено животных",
    line={"color": "#191919", "width": 2},
    marker={"size": 6},
    hovertemplate="порог %{x}: найдено %{y:.0%}<extra></extra>",
)
fig.add_vline(x=det_threshold, line={"color": ui.MUTED, "width": 1, "dash": "dot"})
fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
fig.update_xaxes(title="порог детектора")
fig.update_layout(legend={"orientation": "h", "y": -0.3})
st.plotly_chart(ui.style_figure(fig, 300), use_container_width=True)
st.caption("Выше порог: меньше кадров человеку, но больше пропущенных животных.")

st.subheader("Ответы модели по классам")
m = confusion(lila, det_threshold)
share = m.div(m.sum(axis=1), axis=0)
fig = go.Figure(
    go.Heatmap(
        z=share.to_numpy(),
        x=share.columns,
        y=share.index,
        # нули не подписываем, иначе сетка нечитаема
        text=np.where(m.to_numpy() > 0, m.to_numpy(), ""),
        texttemplate="%{text}",
        colorscale=ui.BLUES,
        zmin=0,
        zmax=1,
        xgap=2,
        ygap=2,
        colorbar={"title": "доля", "tickformat": ".0%", "thickness": 10},
        hovertemplate="на кадре %{y}, модель: %{x}, %{text} кадров<extra></extra>",
    )
)
fig.update_xaxes(title="ответ модели", tickangle=-40)
fig.update_yaxes(title="разметка", autorange="reversed")
st.plotly_chart(ui.style_figure(fig, 520), use_container_width=True)
st.caption(
    "Только кадры с животными. animal: ответ слишком общий, например mammal. "
    "Число: кадров, цвет: доля строки."
)

st.subheader("Камчатские виды")
if kam.empty:
    st.info("Нет фото с Камчатки.")
else:
    kam = kam.assign(found=kam["det_animal"] >= det_threshold)
    st.caption(
        f"{len(kam)} фото iNaturalist с Камчатки, животное найдено на "
        f"{kam['found'].mean():.0%}. Это не кадры фотоловушек, ракурс лучше."
    )
    grid = st.columns(4)
    for i, r in enumerate(kam.itertuples()):
        cell = grid[i % 4]
        cell.image(str(gallery / r.thumb), use_container_width=True)
        cell.caption(
            f"на фото: {r.common_name}. модель: {answer(r.species)} {r.species_score:.2f}. "
            f"{r.attribution}"
        )

st.subheader("Очередь на проверку")
queue = review_queue(lila, det_threshold, accept_score)
st.caption(
    f"{len(queue)} кадров, сначала самые неуверенные. "
    "Картинки есть для первых кадров при порогах из конфига."
)
with_thumb = queue[queue["thumb"].fillna("").ne("")].head(8)
grid = st.columns(4)
for i, r in enumerate(with_thumb.itertuples()):
    cell = grid[i % 4]
    cell.image(str(gallery / r.thumb), use_container_width=True)
    boxes = json.loads(r.boxes)
    cell.caption(
        f"разметка: {r.truth}. модель: {answer(r.species)}, {r.species_score:.2f}, "
        f"рамок {len(boxes)}"
    )
shown = queue.assign(species=queue["species"].map(answer))
shown = shown[["image_id", "truth", "species", "species_score", "det_animal"]].rename(
    columns={
        "image_id": "кадр",
        "truth": "разметка",
        "species": "ответ модели",
        "species_score": "уверенность",
        "det_animal": "детектор",
    }
)
st.dataframe(shown, hide_index=True, use_container_width=True, height=260)
