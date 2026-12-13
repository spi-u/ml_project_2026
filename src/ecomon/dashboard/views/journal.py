import pandas as pd
import streamlit as st

from ecomon.dashboard import components as ui

DELIVERY_LABELS = {
    "sent": "отправлено отдельно",
    "digest": "отправлено в сводке",
    "cooldown": "пауза перед повтором",
    "archive": "архив",
    "journal": "только журнал",
    "pending": "в очереди",
}

cfg, rules = ui.config()
path = ui.db_path()

st.title("Журнал оповещений")
st.caption(
    "Все срабатывания правил. Критичные уходят в Telegram сразу, остальные одной сводкой. "
    "Повтор ждет паузу правила, уровень info остается только здесь."
)

alerts = ui.alerts(path)
if alerts.empty:
    st.info("Оповещений нет. Запустите `make demo`.")
    st.stop()

alerts = alerts.assign(delivery=alerts["delivery"].fillna("pending"))
site_names = {s["id"]: s["name"] for s in cfg["sites"]}
titles = {r["id"]: r["title"] for r in rules}

counts = alerts["delivery"].value_counts()
cols = st.columns(5)
cols[0].metric("Всего", len(alerts))
cols[1].metric("Отправлено", int(counts.get("sent", 0) + counts.get("digest", 0)))
cols[2].metric("Пауза", int(counts.get("cooldown", 0)))
cols[3].metric("Архив", int(counts.get("archive", 0)))
cols[4].metric("Только журнал", int(counts.get("journal", 0)))

c1, c2, c3, c4 = st.columns(4)
levels = c1.multiselect(
    "Уровень",
    ["critical", "warning", "info"],
    default=["critical", "warning"],
    format_func=ui.SEVERITY_LABELS.get,
)
sites = c2.multiselect(
    "Точка", sorted(alerts["site_id"].unique()), format_func=lambda s: site_names.get(s, s)
)
rule_ids = c3.multiselect(
    "Правило", sorted(alerts["rule_id"].unique()), format_func=lambda r: titles.get(r, r)
)
delivery = c4.multiselect("Отправка", list(DELIVERY_LABELS), format_func=DELIVERY_LABELS.get)
end = alerts["end_ts"].dt.tz_convert("UTC").dt.date
lo, hi = end.min(), end.max()
period = st.slider("Конец эпизода", min_value=lo, max_value=hi, value=(lo, hi), format="YYYY-MM-DD")

mask = alerts["severity"].isin(levels) & end.between(*period)
if sites:
    mask &= alerts["site_id"].isin(sites)
if rule_ids:
    mask &= alerts["rule_id"].isin(rule_ids)
if delivery:
    mask &= alerts["delivery"].isin(delivery)
shown = alerts[mask].sort_values("end_ts", ascending=False)

table = pd.DataFrame(
    {
        "уровень": shown["severity"].map(ui.SEVERITY_LABELS),
        "начало": shown["start_ts"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d"),
        "конец": shown["end_ts"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d"),
        "точка": shown["site_id"].map(lambda s: site_names.get(s, s)),
        "правило": shown["rule_id"].map(lambda r: titles.get(r, r)),
        "статус": shown["status"].map({"firing": "идет", "resolved": "погас"}),
        "отправка": shown["delivery"].map(DELIVERY_LABELS),
        "отправлено": shown["notified_at"]
        .dt.tz_convert("UTC")
        .dt.strftime("%Y-%m-%d %H:%M")
        .fillna(""),
        "подробности": shown["message"].map(ui.message_details),
    }
)
st.caption(f"показано {len(table)} из {len(alerts)}")
st.dataframe(table, hide_index=True, use_container_width=True, height=520)
st.download_button(
    "Скачать CSV",
    # bom нужен, чтобы excel открыл кириллицу без вопросов
    table.to_csv(index=False).encode("utf-8-sig"),
    file_name="alerts.csv",
    mime="text/csv",
)
