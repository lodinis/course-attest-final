"""Экран 1: Диспетчер обращений (одиночный разбор и пакетная обработка CSV)."""

from __future__ import annotations

import hashlib
import html
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ui_helpers import (
    add_ticket_to_queue,
    get_cached_models,
    init_session_state,
    inject_styles,
    render_sidebar,
)
from src.inference import (
    CATEGORY_LABELS,
    ESCALATION_LABELS,
    MODEL_DISPLAY_NAMES,
    PRIORITY_LABELS,
    SAMPLE_TICKETS,
    SENTIMENT_LABELS,
    build_sample_csv_bytes,
    detect_text_column,
    highlight_keywords_html,
    predict_batch,
    predict_single,
    read_csv_safe,
)

init_session_state()
inject_styles()
selected_model, confidence_threshold = render_sidebar()

st.title("Диспетчер обращений")
st.caption(
    "Автоматическая маршрутизация и приоритизация входящих обращений в техподдержку B2B-платформы электронной регистрации."
)


def _badge_class_priority(priority: str) -> str:
    if priority == "High":
        return "badge-high"
    if priority == "Medium":
        return "badge-med"
    return "badge-low"


def _badge_class_sentiment(sentiment: str) -> str:
    if sentiment == "Negative":
        return "badge-high"
    if sentiment == "Positive":
        return "badge-low"
    return "badge-neutral"


def _clear_ticket() -> None:
    st.session_state["ticket_text"] = ""
    st.session_state["last_single_result"] = None
    st.session_state["last_single_text"] = ""


def _run_single_analysis(text: str) -> None:
    cleaned = text.strip()
    if not cleaned:
        st.session_state["last_single_result"] = None
        st.session_state["last_single_text"] = ""
        st.warning("Введите текст обращения или выберите один из готовых примеров выше.")
        return

    try:
        models = get_cached_models(selected_model)
        result = predict_single(
            cleaned,
            model_key=selected_model,
            models=models,
            confidence_threshold=confidence_threshold,
        )
        st.session_state["last_single_result"] = result
        st.session_state["last_single_text"] = cleaned
    except Exception as exc:
        st.error(f"Не удалось выполнить разбор обращения: {exc}")


tab_single, tab_batch = st.tabs(["Новое обращение", "Пакетный разбор CSV"])

with tab_single:
    st.markdown("**Быстрые примеры**")
    sample_cols = st.columns(len(SAMPLE_TICKETS))
    clicked_sample_text: str | None = None
    for idx, (col, sample) in enumerate(zip(sample_cols, SAMPLE_TICKETS)):
        if col.button(sample["title"], key=f"sample_btn_{idx}", width="stretch"):
            st.session_state["ticket_text"] = sample["text"]
            clicked_sample_text = sample["text"]

    ticket_text = st.text_area(
        "Текст обращения клиента",
        key="ticket_text",
        height=135,
        placeholder="Например: Срочно! Заявка REQ-4512 горит, клиент не может подписать документы...",
    )

    btn_cols = st.columns([1.4, 1.4, 5])
    analyze_clicked = btn_cols[0].button("Разобрать обращение", type="primary", width="stretch")
    btn_cols[1].button("Очистить", on_click=_clear_ticket, width="stretch")

    if clicked_sample_text is not None:
        _run_single_analysis(clicked_sample_text)
    elif analyze_clicked:
        _run_single_analysis(ticket_text)

    result = st.session_state.get("last_single_result")
    analyzed_text = st.session_state.get("last_single_text", "")

    if result and analyzed_text:
        labels = result["labels"]
        routing = result["routing"]
        probs = result["probs"]
        conf_pct = result["confidence"] * 100
        avg_conf_pct = result["avg_confidence"] * 100

        queue_name = html.escape(routing["queue"])
        owner_name = html.escape(routing["owner"])
        sla_text = html.escape(routing["sla"])
        action_text = html.escape(routing["action"])

        esc_badge = (
            f'<span class="badge badge-esc">{html.escape(ESCALATION_LABELS["True"])}</span>'
            if labels["human_escalation"] == "True"
            else f'<span class="badge badge-low">{html.escape(ESCALATION_LABELS["False"])}</span>'
        )
        conf_badge_cls = "badge-med" if result["low_confidence"] else "badge-info"
        model_label = html.escape(result["model_name"])

        st.markdown(
            f"""
            <div class="route-card">
                <div class="route-title">Рекомендованная очередь · {owner_name}</div>
                <div class="route-queue">{queue_name}</div>
                <div class="badge-row">
                    <span class="badge {_badge_class_priority(labels['priority'])}">{html.escape(PRIORITY_LABELS[labels['priority']])}</span>
                    {esc_badge}
                    <span class="badge {_badge_class_sentiment(labels['sentiment'])}">Тон: {html.escape(SENTIMENT_LABELS[labels['sentiment']])}</span>
                    <span class="badge {conf_badge_cls}">Уверенность: {conf_pct:.0f}%</span>
                    <span class="badge badge-neutral">{sla_text}</span>
                </div>
                <div><b>Рекомендованное действие:</b> {action_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result["low_confidence"]:
            st.warning(
                f"Минимальная уверенность по основным признакам ({conf_pct:.0f}%) ниже порога "
                f"{confidence_threshold * 100:.0f}%. Рекомендуется ручная проверка диспетчером."
            )
        if result["model_name"] != MODEL_DISPLAY_NAMES[selected_model]:
            st.info(
                f"Результат выше посчитан моделью {result['model_name']}. "
                f"Нажмите «Разобрать обращение», чтобы пересчитать на {MODEL_DISPLAY_NAMES[selected_model]}."
            )

        last_added_notice = st.session_state.pop("last_added_notice", None)
        if last_added_notice:
            st.success(last_added_notice)

        action_cols = st.columns([2.2, 5])
        if action_cols[0].button("Взять в очередь", type="primary", width="stretch"):
            new_id = add_ticket_to_queue(analyzed_text, result, prefix="NEW")
            st.session_state["last_added_notice"] = (
                f"Обращение {new_id} добавлено в очередь. Оно доступно на экране «Очередь и нагрузка»."
            )
            st.rerun()
        action_cols[1].caption(
            f"Модель: {model_label} · средняя уверенность по 4 задачам: {avg_conf_pct:.0f}% · "
            f"время расчёта: {result['latency_ms']:.1f} мс"
        )

        if result["model_key"] == "logreg":
            st.markdown("**Подсветка ключевых слов (LogisticRegression)**")
            cat_kws = result["keywords"]["category"]
            kw_task = st.radio(
                "Показать вклад слов для признака",
                options=["category", "priority", "human_escalation", "sentiment"],
                format_func=lambda t: {
                    "category": "Отдел",
                    "priority": "Приоритет",
                    "human_escalation": "Эскалация",
                    "sentiment": "Тон клиента",
                }[t],
                horizontal=True,
            )
            chosen_kws = result["keywords"][kw_task]
            highlighted = highlight_keywords_html(analyzed_text, chosen_kws)
            st.markdown(f'<div class="kw-box">{highlighted}</div>', unsafe_allow_html=True)
            if chosen_kws:
                chips = ", ".join(f"{word} (+{score:.2f})" for word, score in chosen_kws)
                st.caption(f"Наибольший вклад в выбранный класс: {chips}")
            elif not cat_kws:
                st.caption("Для этого текста не нашлось положительных маркеров в словаре TF-IDF.")
        else:
            st.caption(
                "Подсветка ключевых слов по весам признаков доступна для модели LogisticRegression (переключатель слева)."
            )

        with st.expander("Вероятности по всем классам"):
            p_cols = st.columns(4)
            task_meta = [
                ("category", "Отдел", CATEGORY_LABELS),
                ("priority", "Приоритет", PRIORITY_LABELS),
                ("human_escalation", "Эскалация", ESCALATION_LABELS),
                ("sentiment", "Тон клиента", SENTIMENT_LABELS),
            ]
            for col, (task_key, title, label_map) in zip(p_cols, task_meta):
                with col:
                    st.markdown(f"**{title}**")
                    sorted_items = sorted(probs[task_key].items(), key=lambda x: x[1], reverse=True)
                    prob_df = pd.DataFrame(
                        [{"Класс": label_map.get(k, k), "Вероятность": v} for k, v in sorted_items]
                    )
                    st.dataframe(
                        prob_df,
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "Вероятность": st.column_config.ProgressColumn(
                                "Вероятность",
                                min_value=0.0,
                                max_value=1.0,
                                format="%.2f",
                            )
                        },
                    )


with tab_batch:
    top_cols = st.columns([3.5, 1.5])
    with top_cols[0]:
        st.markdown("Загрузите CSV-файл с обращениями, чтобы разметить их разом и скачать готовый результат.")
    with top_cols[1]:
        st.download_button(
            "Скачать пример CSV",
            data=build_sample_csv_bytes(),
            file_name="sample_tickets.csv",
            mime="text/csv",
            width="stretch",
        )

    uploaded = st.file_uploader(
        "Файл с обращениями (.csv)",
        type=["csv"],
        help="Поддерживаются UTF-8, UTF-8-SIG и Windows-1251, разделители `,`, `;` и табуляция.",
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        df_in, encoding_used, err = read_csv_safe(raw_bytes)
        if err:
            st.session_state["last_batch_df"] = None
            st.session_state["last_batch_meta"] = None
            st.error(err)
        elif df_in is not None:
            detected_col = detect_text_column(df_in)
            cols = [str(c) for c in df_in.columns]
            if detected_col is None:
                st.warning(
                    "Не удалось автоматически определить колонку с текстом обращения. "
                    "Проверьте файл или выберите нужную колонку вручную."
                )
            default_idx = cols.index(detected_col) if detected_col in cols else 0

            sel_cols = st.columns([2.5, 1.8, 2.7])
            text_col = sel_cols[0].selectbox(
                "Колонка с текстом обращения",
                options=cols,
                index=default_idx,
            )
            run_batch_clicked = sel_cols[1].button(
                "Разметить все строки",
                type="primary",
                width="stretch",
            )
            sel_cols[2].caption(
                f"Строк: {len(df_in)} · кодировка: {encoding_used} · модель: {MODEL_DISPLAY_NAMES[selected_model]}"
            )

            non_empty_count = int(df_in[text_col].fillna("").astype(str).str.strip().ne("").sum())
            if non_empty_count == 0:
                st.warning(f"В колонке «{text_col}» нет непустых текстов. Выберите другую колонку.")
            elif run_batch_clicked:
                try:
                    texts = df_in[text_col].fillna("").astype(str).tolist()
                    models = get_cached_models(selected_model)
                    with st.spinner(f"Разметка {len(texts)} строк моделью {MODEL_DISPLAY_NAMES[selected_model]}..."):
                        preds, elapsed_ms = predict_batch(
                            texts,
                            model_key=selected_model,
                            models=models,
                            confidence_threshold=confidence_threshold,
                        )

                    out_df = df_in.copy()
                    out_df["category"] = [r["labels"]["category"] for r in preds]
                    out_df["priority"] = [r["labels"]["priority"] for r in preds]
                    out_df["human_escalation"] = [r["labels"]["human_escalation"] == "True" for r in preds]
                    out_df["sentiment"] = [r["labels"]["sentiment"] for r in preds]
                    out_df["confidence"] = [r["confidence"] for r in preds]
                    out_df["low_confidence"] = [r["low_confidence"] for r in preds]
                    out_df["queue"] = [r["routing"]["queue"] for r in preds]
                    out_df["sla"] = [r["routing"]["sla"] for r in preds]
                    out_df["action"] = [r["routing"]["action"] for r in preds]
                    out_df["_text_for_queue"] = texts

                    batch_hash = hashlib.md5(
                        (uploaded.name + str(len(texts)) + selected_model).encode("utf-8")
                    ).hexdigest()[:10]
                    st.session_state["last_batch_df"] = out_df
                    st.session_state["last_batch_meta"] = {
                        "file_name": uploaded.name,
                        "model_name": MODEL_DISPLAY_NAMES[selected_model],
                        "elapsed_ms": elapsed_ms,
                        "text_col": text_col,
                        "batch_hash": batch_hash,
                    }
                except Exception as exc:
                    st.error(f"Ошибка при пакетной разметке: {exc}")

    batch_df: pd.DataFrame | None = st.session_state.get("last_batch_df")
    batch_meta: dict | None = st.session_state.get("last_batch_meta")

    if batch_df is not None and batch_meta is not None:
        st.divider()
        st.markdown(
            f"**Результат разметки:** `{batch_meta['file_name']}` "
            f"({batch_meta['model_name']}, {batch_meta['elapsed_ms']:.1f} мс)"
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Обработано строк", len(batch_df))
        k2.metric("Высокий приоритет (High)", int((batch_df["priority"] == "High").sum()))
        k3.metric("Требуют специалиста", int(batch_df["human_escalation"].sum()))
        k4.metric("Низкая уверенность", int(batch_df["low_confidence"].sum()))

        chart_col, filter_col = st.columns([2.2, 2.8])
        with chart_col:
            dept_counts = (
                batch_df["category"]
                .map(CATEGORY_LABELS)
                .fillna(batch_df["category"])
                .value_counts()
                .reset_index()
            )
            dept_counts.columns = ["Отдел", "Обращений"]
            fig = px.bar(
                dept_counts,
                x="Обращений",
                y="Отдел",
                orientation="h",
                title="Распределение по отделам",
                text="Обращений",
            )
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, width="stretch")

        with filter_col:
            st.markdown("**Быстрый фильтр результата**")
            quick_filter = st.radio(
                "Показать строки",
                options=["Все", "Только High", "Только эскалация", "Низкая уверенность"],
                horizontal=True,
                label_visibility="collapsed",
            )
            filtered = batch_df.copy()
            if quick_filter == "Только High":
                filtered = filtered[filtered["priority"] == "High"]
            elif quick_filter == "Только эскалация":
                filtered = filtered[filtered["human_escalation"]]
            elif quick_filter == "Низкая уверенность":
                filtered = filtered[filtered["low_confidence"]]

            export_df = filtered.drop(columns=["_text_for_queue"], errors="ignore")
            b1, b2 = st.columns(2)
            b1.download_button(
                "Скачать размеченный CSV",
                data=export_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"routed_{batch_meta['file_name']}",
                mime="text/csv",
                width="stretch",
            )
            batch_key = batch_meta["batch_hash"]
            already_added = batch_key in st.session_state["batch_added_keys"]
            if b2.button(
                "Уже в очереди" if already_added else "Добавить в очередь",
                disabled=already_added or batch_df.empty,
                width="stretch",
            ):
                for _, row in batch_df.iterrows():
                    fake_res = {
                        "labels": {
                            "category": str(row["category"]),
                            "priority": str(row["priority"]),
                            "human_escalation": "True" if bool(row["human_escalation"]) else "False",
                            "sentiment": str(row["sentiment"]),
                        },
                        "confidence": float(row["confidence"]),
                    }
                    add_ticket_to_queue(str(row["_text_for_queue"]), fake_res, prefix="CSV")
                st.session_state["batch_added_keys"].add(batch_key)
                st.success(f"В очередь добавлено {len(batch_df)} обращений.")
                st.rerun()

            st.caption(f"Показано {len(filtered)} из {len(batch_df)} строк.")

        display_df = filtered.drop(columns=["_text_for_queue"], errors="ignore").copy()
        display_df["category"] = display_df["category"].map(CATEGORY_LABELS).fillna(display_df["category"])
        display_df["priority"] = display_df["priority"].map(PRIORITY_LABELS).fillna(display_df["priority"])
        display_df["sentiment"] = display_df["sentiment"].map(SENTIMENT_LABELS).fillna(display_df["sentiment"])
        st.dataframe(display_df, width="stretch", hide_index=True)
