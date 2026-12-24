"""Экран 2: Очередь и нагрузка (рабочий дашборд по текущим и историческим обращениям)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ui_helpers import get_combined_queue_df, init_session_state, inject_styles, render_sidebar
from src.inference import CATEGORY_LABELS, PRIORITY_LABELS, SENTIMENT_LABELS

init_session_state()
inject_styles()
render_sidebar()

st.title("Очередь и нагрузка")
st.caption(
    "Рабочий обзор очереди техподдержки: исторические обращения и тикеты, добавленные вручную или из CSV в текущей сессии."
)

try:
    df = get_combined_queue_df()
except Exception as exc:
    st.error(f"Не удалось загрузить данные очереди: {exc}")
    st.stop()

new_in_session = int((df["origin"] == "session").sum())
history_count = int((df["origin"] == "dataset").sum())
history_label = f"История ({history_count})"

f_cols = st.columns([1.6, 1.8, 1.4, 1.3, 1.4])
source_choice = f_cols[0].selectbox(
    "Источник",
    options=["Все", "Добавленные в сессии", history_label],
)
cat_options = list(CATEGORY_LABELS.keys())
sel_cats = f_cols[1].multiselect(
    "Отдел",
    options=cat_options,
    format_func=lambda k: CATEGORY_LABELS[k],
    placeholder="Все отделы",
)
sel_priorities = f_cols[2].multiselect(
    "Приоритет",
    options=["High", "Medium", "Low"],
    format_func=lambda k: PRIORITY_LABELS[k],
    placeholder="Любой",
)
esc_choice = f_cols[3].selectbox(
    "Эскалация",
    options=["Все", "Нужен специалист", "1-я линия"],
)
sel_sentiments = f_cols[4].multiselect(
    "Тон клиента",
    options=["Negative", "Neutral", "Positive"],
    format_func=lambda k: SENTIMENT_LABELS[k],
    placeholder="Любой",
)

search_query = st.text_input(
    "Поиск по тексту или ID обращения",
    placeholder="Например: REQ-3310, приостановка, NEW-001, VPN...",
)

filtered = df.copy()
if source_choice == "Добавленные в сессии":
    filtered = filtered[filtered["origin"] == "session"]
elif source_choice == history_label:
    filtered = filtered[filtered["origin"] == "dataset"]

if sel_cats:
    filtered = filtered[filtered["category"].isin(sel_cats)]
if sel_priorities:
    filtered = filtered[filtered["priority"].isin(sel_priorities)]
if esc_choice == "Нужен специалист":
    filtered = filtered[filtered["human_escalation"]]
elif esc_choice == "1-я линия":
    filtered = filtered[~filtered["human_escalation"]]
if sel_sentiments:
    filtered = filtered[filtered["sentiment"].isin(sel_sentiments)]

if search_query.strip():
    q = search_query.strip().lower()
    mask = (
        filtered["text_raw"].str.lower().str.contains(q, regex=False, na=False)
        | filtered["record_id"].str.lower().str.contains(q, regex=False, na=False)
    )
    filtered = filtered[mask]

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Всего обращений",
    len(filtered),
    delta=f"+{new_in_session} в сессии" if new_in_session > 0 else None,
)
k2.metric("Высокий приоритет (High)", int((filtered["priority"] == "High").sum()))
k3.metric("Требуют специалиста", int(filtered["human_escalation"].sum()))
k4.metric("Негативный тон", int((filtered["sentiment"] == "Negative").sum()))

if filtered.empty:
    st.info("По выбранным фильтрам обращений не найдено. Ослабьте фильтры или добавьте новое обращение на главной странице.")
    st.stop()

st.divider()

c1, c2, c3 = st.columns(3)

with c1:
    by_dept = filtered["category_ru"].value_counts().reset_index()
    by_dept.columns = ["Отдел", "Количество"]
    fig_dept = px.bar(
        by_dept,
        x="Количество",
        y="Отдел",
        orientation="h",
        title="Нагрузка по отделам",
        text="Количество",
    )
    fig_dept.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=42, b=10),
        yaxis={"categoryorder": "total ascending"},
    )
    st.plotly_chart(fig_dept, width="stretch")

with c2:
    prio_df = filtered.groupby(["category_ru", "priority"], as_index=False).size()
    prio_df.columns = ["Отдел", "Приоритет", "Количество"]
    fig_prio = px.bar(
        prio_df,
        x="Отдел",
        y="Количество",
        color="Приоритет",
        title="Приоритеты по отделам",
        category_orders={"Приоритет": ["High", "Medium", "Low"]},
        color_discrete_map={"High": "#d63344", "Medium": "#f59e0b", "Low": "#198754"},
        barmode="stack",
    )
    fig_prio.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=42, b=10),
        xaxis_tickangle=-25,
        legend_title_text="",
    )
    st.plotly_chart(fig_prio, width="stretch")

with c3:
    esc_df = filtered.groupby(["category_ru", "escalation_ru"], as_index=False).size()
    esc_df.columns = ["Отдел", "Маршрут", "Количество"]
    fig_esc = px.bar(
        esc_df,
        x="Отдел",
        y="Количество",
        color="Маршрут",
        title="Эскалации по отделам",
        color_discrete_map={
            "Нужен специалист": "#b82b6f",
            "Можно закрыть шаблоном / 1-я линия": "#0d6efd",
        },
        barmode="stack",
    )
    fig_esc.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=42, b=10),
        xaxis_tickangle=-25,
        legend_title_text="",
    )
    st.plotly_chart(fig_esc, width="stretch")

st.subheader(f"Список обращений ({len(filtered)})")
show_cols = [
    "record_id",
    "origin_ru",
    "category_ru",
    "priority_ru",
    "escalation_ru",
    "sentiment_ru",
    "confidence",
    "model_used",
    "text_raw",
]
table_df = filtered[show_cols].rename(
    columns={
        "record_id": "ID",
        "origin_ru": "Источник",
        "category_ru": "Отдел",
        "priority_ru": "Приоритет",
        "escalation_ru": "Эскалация",
        "sentiment_ru": "Тон клиента",
        "confidence": "Уверенность",
        "model_used": "Модель",
        "text_raw": "Текст обращения",
    }
)
st.dataframe(
    table_df,
    width="stretch",
    hide_index=True,
    height=420,
    column_config={
        "Уверенность": st.column_config.NumberColumn("Уверенность", format="%.2f"),
        "Текст обращения": st.column_config.TextColumn("Текст обращения", width="large"),
    },
)
