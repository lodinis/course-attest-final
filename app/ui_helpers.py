"""Общие помощники Streamlit-приложения: кеш моделей, очередь сессии, боковая панель."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference import (
    CATEGORY_LABELS,
    DATA_PATH,
    ESCALATION_LABELS,
    MODEL_DISPLAY_NAMES,
    MODEL_OPTIONS,
    PRIORITY_LABELS,
    SENTIMENT_LABELS,
    load_models,
    load_tickets_data,
)


def init_session_state() -> None:
    """Инициализирует состояние сессии один раз при старте."""
    defaults: dict[str, Any] = {
        "model_key": "rubert",
        "confidence_threshold": 0.55,
        "session_queue": [],
        "next_ticket_num": 1,
        "ticket_text": "",
        "last_single_result": None,
        "last_single_text": "",
        "last_batch_df": None,
        "last_batch_meta": None,
        "batch_added_keys": set(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(show_spinner="Загрузка моделей...")
def get_cached_models(model_key: str) -> dict[str, Any]:
    """Кеширует выбранный набор моделей между перезапусками интерфейса."""
    return load_models(model_key)


@st.cache_data(show_spinner=False)
def get_cached_data() -> pd.DataFrame:
    """Кеширует датасет исторических обращений."""
    return load_tickets_data(DATA_PATH)


def inject_styles() -> None:
    """Добавляет компактные стили для карточек, бейджей и подсветки слов."""
    st.markdown(
        """
        <style>
        .route-card {
            border: 1px solid rgba(128, 128, 128, 0.28);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin: 0.4rem 0 0.8rem 0;
            background: rgba(128, 128, 128, 0.05);
        }
        .route-title {
            font-size: 0.82rem;
            opacity: 0.72;
            margin-bottom: 0.15rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .route-queue {
            font-size: 1.35rem;
            font-weight: 700;
            margin-bottom: 0.55rem;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.65rem;
        }
        .badge {
            display: inline-block;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            border: 1px solid transparent;
        }
        .badge-high {
            background: rgba(220, 53, 69, 0.14);
            color: #d63344;
            border-color: rgba(220, 53, 69, 0.35);
        }
        .badge-med {
            background: rgba(245, 158, 11, 0.14);
            color: #c27803;
            border-color: rgba(245, 158, 11, 0.35);
        }
        .badge-low {
            background: rgba(25, 135, 84, 0.14);
            color: #198754;
            border-color: rgba(25, 135, 84, 0.35);
        }
        .badge-esc {
            background: rgba(214, 51, 132, 0.14);
            color: #b82b6f;
            border-color: rgba(214, 51, 132, 0.35);
        }
        .badge-neutral {
            background: rgba(108, 117, 125, 0.14);
            color: inherit;
            border-color: rgba(108, 117, 125, 0.32);
        }
        .badge-info {
            background: rgba(13, 110, 253, 0.12);
            color: #0d6efd;
            border-color: rgba(13, 110, 253, 0.32);
        }
        .kw-box {
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            line-height: 1.65;
            background: rgba(128, 128, 128, 0.04);
        }
        .kw-mark {
            background: rgba(255, 193, 7, 0.38);
            color: inherit;
            padding: 0.05rem 0.25rem;
            border-radius: 4px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, float]:
    """Отрисовывает общую боковую панель с выбором модели и счётчиком очереди."""
    init_session_state()

    with st.sidebar:
        st.markdown("### Настройки диспетчера")
        model_keys = list(MODEL_OPTIONS.keys())
        current_idx = model_keys.index(st.session_state["model_key"]) if st.session_state["model_key"] in model_keys else 0
        selected_model = st.selectbox(
            "Модель для разметки",
            options=model_keys,
            index=current_idx,
            format_func=lambda k: MODEL_OPTIONS[k],
            key="sidebar_model_select",
        )
        st.session_state["model_key"] = selected_model

        threshold = st.slider(
            "Порог уверенности (ручная проверка)",
            min_value=0.30,
            max_value=0.90,
            value=float(st.session_state["confidence_threshold"]),
            step=0.05,
            help="Если минимальная уверенность по категории, приоритету или эскалации ниже порога, карточка помечается для ручной проверки.",
        )
        st.session_state["confidence_threshold"] = threshold

        st.divider()
        new_count = len(st.session_state["session_queue"])
        st.metric("Новых тикетов в очереди", new_count)
        if new_count > 0:
            if st.button("Очистить очередь сессии", width="stretch"):
                st.session_state["session_queue"] = []
                st.session_state["batch_added_keys"] = set()
                st.rerun()

        st.caption(
            f"Активная модель: **{MODEL_DISPLAY_NAMES[selected_model]}** (CPU). "
            "Добавленные обращения сразу появляются на экране «Очередь и нагрузка»."
        )

    return selected_model, threshold


def add_ticket_to_queue(
    text: str,
    result: dict[str, Any],
    prefix: str = "NEW",
) -> str:
    """Добавляет размеченное обращение в очередь текущей сессии."""
    init_session_state()
    num = int(st.session_state["next_ticket_num"])
    ticket_id = f"{prefix}-{num:03d}"
    st.session_state["next_ticket_num"] = num + 1

    labels = result["labels"]
    record = {
        "record_id": ticket_id,
        "origin": "session",
        "text_raw": text.strip(),
        "category": labels["category"],
        "priority": labels["priority"],
        "sentiment": labels["sentiment"],
        "human_escalation": labels["human_escalation"] == "True",
        "confidence": float(result["confidence"]),
        "model_used": MODEL_DISPLAY_NAMES.get(st.session_state["model_key"], st.session_state["model_key"]),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    st.session_state["session_queue"].append(record)
    return ticket_id


def get_combined_queue_df() -> pd.DataFrame:
    """Объединяет исторические тикеты с новыми обращениями текущей сессии."""
    init_session_state()
    base = get_cached_data()[
        ["record_id", "text_raw", "category", "priority", "sentiment", "human_escalation"]
    ].copy()
    base["origin"] = "dataset"
    base["confidence"] = pd.NA
    base["model_used"] = "разметка датасета"
    base["created_at"] = ""

    new_items = st.session_state["session_queue"]
    if new_items:
        new_df = pd.DataFrame(new_items)
        combined = pd.concat([new_df, base], ignore_index=True)
    else:
        combined = base

    combined["category_ru"] = combined["category"].map(CATEGORY_LABELS).fillna(combined["category"])
    combined["priority_ru"] = combined["priority"].map(PRIORITY_LABELS).fillna(combined["priority"])
    combined["sentiment_ru"] = combined["sentiment"].map(SENTIMENT_LABELS).fillna(combined["sentiment"])
    combined["escalation_ru"] = combined["human_escalation"].map(
        {True: ESCALATION_LABELS["True"], False: ESCALATION_LABELS["False"]}
    )
    origin_map = {
        "session": "Добавлено в сессии",
        "dataset": "История (датасет)",
    }
    combined["origin_ru"] = combined["origin"].map(origin_map).fillna(combined["origin"])
    return combined
