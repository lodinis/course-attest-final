"""Экран 3: Качество моделей (сводка метрик, матрица ошибок, ограничения и доп. таблицы)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ui_helpers import init_session_state, inject_styles, render_sidebar
from src.inference import MODELS_DIR, load_classic_config

init_session_state()
inject_styles()
render_sidebar()

st.title("Качество моделей")
st.caption(
    "Сводные метрики кросс-валидации (5 фолдов, StratifiedGroupKFold по family_id, 458 обращений) "
    "и скорость работы на CPU."
)

TARGET_RU = {
    "category": "Отдел (category)",
    "priority": "Приоритет (priority)",
    "human_escalation": "Эскалация (human_escalation)",
    "sentiment": "Тон клиента (sentiment)",
}

SAVED_STATUS = {
    "rubert-tiny2": "В приложении (основная)",
    "LogisticRegression": "В приложении (быстрая)",
    "SGDClassifier": "Только сравнение CV",
    "LinearSVC": "Только сравнение CV",
    "Случайный (по долям классов)": "Базовый уровень",
    "Всегда частый класс": "Базовый уровень",
}

MODEL_ORDER = (
    "rubert-tiny2",
    "LogisticRegression",
    "SGDClassifier",
    "LinearSVC",
    "Случайный (по долям классов)",
    "Всегда частый класс",
)


@st.cache_data(show_spinner=False)
def load_reports() -> dict[str, object]:
    return {
        "classic": pd.read_csv(MODELS_DIR / "metrics_classic_cv.csv", encoding="utf-8-sig"),
        "compare": pd.read_csv(MODELS_DIR / "metrics_compare_cv.csv", encoding="utf-8-sig"),
        "dummy": pd.read_csv(MODELS_DIR / "metrics_dummy_cv.csv", encoding="utf-8-sig"),
        "per_class": pd.read_csv(MODELS_DIR / "metrics_per_class.csv", encoding="utf-8-sig"),
        "latency": pd.read_csv(MODELS_DIR / "latency_cpu.csv", encoding="utf-8-sig"),
        "critical": pd.read_csv(MODELS_DIR / "critical_metrics.csv", encoding="utf-8-sig"),
        "features": pd.read_csv(MODELS_DIR / "top_features_logreg.csv", encoding="utf-8-sig"),
        "errors": pd.read_csv(MODELS_DIR / "error_examples.csv", encoding="utf-8-sig"),
        "cm": json.loads((MODELS_DIR / "confusion_matrices.json").read_text(encoding="utf-8")),
        "classic_cfg": load_classic_config(MODELS_DIR),
    }


try:
    reports = load_reports()
except Exception as exc:
    st.error(f"Не удалось загрузить таблицы метрик из папки models/: {exc}")
    st.stop()

df_classic: pd.DataFrame = reports["classic"]  # type: ignore[assignment]
df_compare: pd.DataFrame = reports["compare"]  # type: ignore[assignment]
df_dummy: pd.DataFrame = reports["dummy"]  # type: ignore[assignment]
df_per_class: pd.DataFrame = reports["per_class"]  # type: ignore[assignment]
df_latency: pd.DataFrame = reports["latency"]  # type: ignore[assignment]
df_critical: pd.DataFrame = reports["critical"]  # type: ignore[assignment]
df_features: pd.DataFrame = reports["features"]  # type: ignore[assignment]
df_errors: pd.DataFrame = reports["errors"]  # type: ignore[assignment]
cm_data: dict = reports["cm"]  # type: ignore[assignment]
classic_cfg: dict = reports["classic_cfg"]  # type: ignore[assignment]

# Объединяем рабочие модели и обе простейшие модели для сравнения (без дублей).
working_compare = df_compare[~df_compare["Model"].isin(df_dummy["Model"].unique())]
all_per_task = pd.concat([working_compare, df_dummy], ignore_index=True)

latency_map = {
    "rubert-tiny2": df_latency[df_latency["Model"].str.contains("rubert")],
    "LogisticRegression": df_latency[df_latency["Model"].str.contains("LogisticRegression")],
    "SGDClassifier": df_latency[df_latency["Model"].str.contains("SGDClassifier")],
    "LinearSVC": df_latency[df_latency["Model"].str.contains("LinearSVC")],
}

summary_rows = []
for model_name in MODEL_ORDER:
    sub = all_per_task[all_per_task["Model"] == model_name]
    if sub.empty:
        continue
    sub_main3 = sub[sub["Target"] != "sentiment"]
    lat = latency_map.get(model_name, pd.DataFrame())
    ms_1 = float(lat["ms_1_all4"].iloc[0]) if not lat.empty else np.nan
    ms_100 = float(lat["ms_100_all4"].iloc[0]) if not lat.empty else np.nan
    summary_rows.append(
        {
            "Модель": model_name,
            "Статус": SAVED_STATUS.get(model_name, ""),
            "F1-macro (4 задачи)": round(float(sub["F1_macro"].mean()), 4),
            "F1-macro (3 осн.)": round(float(sub_main3["F1_macro"].mean()), 4),
            "F1-weighted (4 задачи)": round(float(sub["F1_weighted"].mean()), 4),
            "Accuracy (4 задачи)": round(float(sub["Accuracy"].mean()), 4),
            "CPU: 1 тикет × 4 (мс)": "—" if pd.isna(ms_1) else f"{ms_1:.2f}",
            "CPU: 100 тикетов × 4 (мс)": "—" if pd.isna(ms_100) else f"{ms_100:.2f}",
        }
    )

st.subheader("Сводное сравнение моделей")
summary_df = pd.DataFrame(summary_rows)
st.dataframe(summary_df, width="stretch", hide_index=True)
st.caption(
    "В приложении сохранены две модели-победителя: по умолчанию выбрана rubert-tiny2 "
    "(лучший F1-macro во всех 4 задачах), а LogisticRegression доступна как быстрый режим (~1 мс на тикет) "
    f"с подсветкой ключевых слов. Для TF-IDF зафиксирован вариант «{classic_cfg.get('text_variant_name', 'стоп-слова удалены')}» "
    "(отрицания сохранены)."
)

# Короткая заметка об ограничениях моделей по результатам 5-fold CV.
high_crit = df_critical[(df_critical["Target"] == "priority") & (df_critical["Class"] == "High")]
reg_cls = df_per_class[
    (df_per_class["Target"] == "category") & (df_per_class["Class"] == "reg_status_and_suspension")
]
sent_neg = df_critical[(df_critical["Target"] == "sentiment") & (df_critical["Class"] == "Negative")]
sent_pos = df_critical[(df_critical["Target"] == "sentiment") & (df_critical["Class"] == "Positive")]

limit_lines = []
if not high_crit.empty:
    limit_lines.append(
        f"• Срочные обращения (priority = High, {int(high_crit['Support'].iloc[0])} шт.): "
        f"Recall {high_crit['Recall'].min():.2f}–{high_crit['Recall'].max():.2f} — в коротких первых сообщениях "
        "клиенты часто не пишут явных слов срочности."
    )
if not reg_cls.empty:
    limit_lines.append(
        f"• Малочисленная категория reg_status_and_suspension ({int(reg_cls['Support'].iloc[0])} шт.): "
        f"F1 {reg_cls['F1'].min():.2f}–{reg_cls['F1'].max():.2f}."
    )
if not sent_neg.empty and not sent_pos.empty:
    sent_r_min = min(float(sent_neg["Recall"].min()), float(sent_pos["Recall"].min()))
    sent_r_max = max(float(sent_neg["Recall"].max()), float(sent_pos["Recall"].max()))
    limit_lines.append(
        f"• Редкие классы тона (Negative — {int(sent_neg['Support'].iloc[0])} шт., "
        f"Positive — {int(sent_pos['Support'].iloc[0])} шт.): Recall {sent_r_min:.2f}–{sent_r_max:.2f}."
    )

if limit_lines:
    st.warning(
        "**Основные ограничения (5-fold CV на 458 обращениях):**\n"
        + "\n".join(limit_lines)
        + "\n\nПоэтому приложение показывает уверенность прогноза и отмечает сомнительные обращения для ручной проверки."
    )

st.divider()

st.subheader("Интерактивная матрица ошибок")
ctrl_cols = st.columns(2)
cm_target = ctrl_cols[0].selectbox(
    "Признак",
    options=list(cm_data.keys()),
    format_func=lambda t: TARGET_RU.get(t, t),
)
available_models = list(cm_data[cm_target]["matrices"].keys())
default_cm_idx = available_models.index("rubert-tiny2") if "rubert-tiny2" in available_models else 0
cm_model = ctrl_cols[1].selectbox(
    "Модель",
    options=available_models,
    index=default_cm_idx,
)

labels = cm_data[cm_target]["labels"]
matrix = np.array(cm_data[cm_target]["matrices"][cm_model])

fig_cm = px.imshow(
    matrix,
    x=labels,
    y=labels,
    text_auto=True,
    color_continuous_scale="Blues",
    labels={"x": "Предсказанный класс", "y": "Истинный класс", "color": "Тикетов"},
    title=f"{TARGET_RU.get(cm_target, cm_target)} · {cm_model} (458 обращений)",
)
fig_cm.update_layout(height=420, margin=dict(l=20, r=20, t=55, b=20))
st.plotly_chart(fig_cm, width="stretch")

with st.expander("Метрики по каждой задаче и классам"):
    st.markdown("**По всем 4 задачам (включая простейшие модели для сравнения)**")
    per_task_view = all_per_task.copy()
    per_task_view["Target"] = per_task_view["Target"].map(TARGET_RU).fillna(per_task_view["Target"])
    per_task_view = per_task_view.sort_values(["Target", "F1_macro"], ascending=[True, False])
    st.dataframe(per_task_view, width="stretch", hide_index=True)

    st.markdown("**Важные и редкие классы (High, human_escalation = True, Negative, Positive)**")
    crit_view = df_critical.copy()
    crit_view["Target"] = crit_view["Target"].map(TARGET_RU).fillna(crit_view["Target"])
    st.dataframe(crit_view, width="stretch", hide_index=True)

    st.markdown("**Метрики по каждому классу**")
    pc_target = st.selectbox(
        "Показать классы для признака",
        options=sorted(df_per_class["Target"].unique().tolist()),
        format_func=lambda t: TARGET_RU.get(t, t),
        key="pc_target_select",
    )
    pc_view = df_per_class[df_per_class["Target"] == pc_target].copy()
    pc_view["Target"] = pc_view["Target"].map(TARGET_RU).fillna(pc_view["Target"])
    st.dataframe(pc_view, width="stretch", hide_index=True)

with st.expander("Сравнение классических моделей и предобработки текста"):
    classic_agg = (
        df_classic.groupby(["Model", "Text"], as_index=False)["F1_macro"]
        .mean()
        .round(4)
        .sort_values("F1_macro", ascending=False)
    )
    fig_classic = px.bar(
        classic_agg,
        x="Model",
        y="F1_macro",
        color="Text",
        barmode="group",
        title="Средний F1-macro по 4 задачам: влияние удаления стоп-слов",
        labels={"Model": "Модель", "F1_macro": "Средний F1-macro", "Text": "Вариант текста"},
        text_auto=".3f",
    )
    fig_classic.update_layout(height=340, margin=dict(l=15, r=15, t=48, b=15))
    st.plotly_chart(fig_classic, width="stretch")
    st.caption(
        "Сигмоидная калибровка LinearSVC (calibrated) заметно ухудшает редкие классы при дисбалансе, "
        "поэтому для сравнения оставлен обычный LinearSVC. В итоговом приложении используется LogisticRegression."
    )

    classic_view = df_classic.copy()
    classic_view["Target"] = classic_view["Target"].map(TARGET_RU).fillna(classic_view["Target"])
    st.dataframe(classic_view, width="stretch", hide_index=True)

with st.expander("Важные слова LogisticRegression"):
    f_cols = st.columns([2, 2])
    feat_target = f_cols[0].selectbox(
        "Признак",
        options=sorted(df_features["Target"].unique().tolist()),
        format_func=lambda t: TARGET_RU.get(t, t),
        key="feat_target_select",
    )
    feat_classes = sorted(df_features[df_features["Target"] == feat_target]["Class"].astype(str).unique().tolist())
    feat_class = f_cols[1].selectbox(
        "Класс",
        options=feat_classes,
        key="feat_class_select",
    )
    feat_view = df_features[
        (df_features["Target"] == feat_target) & (df_features["Class"].astype(str) == feat_class)
    ].sort_values("Rank")
    st.dataframe(feat_view[["Rank", "Feature", "Weight"]], width="stretch", hide_index=True)

with st.expander("Примеры ошибок моделей"):
    err_targets = ["Все"] + sorted(df_errors["Target"].unique().tolist())
    sel_err_target = st.selectbox(
        "Фильтр по признаку",
        options=err_targets,
        format_func=lambda t: "Все признаки" if t == "Все" else TARGET_RU.get(t, t),
    )
    err_view = df_errors.copy()
    if sel_err_target != "Все":
        err_view = err_view[err_view["Target"] == sel_err_target]
    err_view["Target"] = err_view["Target"].map(TARGET_RU).fillna(err_view["Target"])
    st.dataframe(
        err_view,
        width="stretch",
        hide_index=True,
        column_config={
            "Text": st.column_config.TextColumn("Текст обращения", width="large"),
        },
    )
