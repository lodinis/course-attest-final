"""Точка входа Streamlit-приложения с явной навигацией и русскими названиями разделов."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ui_helpers import init_session_state, inject_styles

st.set_page_config(
    page_title="Диспетчер обращений",
    page_icon="📥",
    layout="wide",
)

init_session_state()
inject_styles()

pg = st.navigation(
    [
        st.Page("pages/dispatcher.py", title="Диспетчер обращений", icon="📥", default=True),
        st.Page("pages/queue.py", title="Очередь и нагрузка", icon="📊"),
        st.Page("pages/models.py", title="Качество моделей", icon="🧪"),
    ]
)

pg.run()
