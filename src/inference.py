"""Инференс, маршрутизация обращений и безопасный разбор CSV для Streamlit."""

from __future__ import annotations

import html
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing import normalize_for_tfidf, normalize_for_transformer

MODELS_DIR = ROOT_DIR / "models"
DATA_PATH = ROOT_DIR / "data" / "tickets_real.csv"
CLASSIC_CONFIG_PATH = MODELS_DIR / "classic_config.json"

TARGETS: tuple[str, ...] = ("category", "priority", "human_escalation", "sentiment")

MODEL_OPTIONS: dict[str, str] = {
    "rubert": "rubert-tiny2 (лучшее качество, CPU)",
    "logreg": "LogisticRegression (быстрая, с подсветкой слов)",
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "rubert": "rubert-tiny2",
    "logreg": "LogisticRegression",
}

CATEGORY_LABELS: dict[str, str] = {
    "ep_issuance_and_app": "Выпуск ЭП и приложение",
    "filing_and_signing": "Подача и подписание",
    "payments_and_tariffs": "Оплата и тарифы",
    "reg_status_and_suspension": "Статусы и приостановки",
    "tech_and_access": "Техподдержка и доступ",
}

PRIORITY_LABELS: dict[str, str] = {
    "High": "Высокий (High)",
    "Medium": "Средний (Medium)",
    "Low": "Низкий (Low)",
}

SENTIMENT_LABELS: dict[str, str] = {
    "Negative": "Негативный",
    "Neutral": "Нейтральный",
    "Positive": "Позитивный",
}

ESCALATION_LABELS: dict[str, str] = {
    "True": "Нужен специалист",
    "False": "Можно закрыть шаблоном / 1-я линия",
}

ROUTING_QUEUES: dict[str, dict[str, str]] = {
    "ep_issuance_and_app": {
        "queue": "Линия ЭП и УЦ",
        "owner": "Инженеры выпуска сертификатов",
    },
    "filing_and_signing": {
        "queue": "Линия сделок и подписания",
        "owner": "Специалисты сопровождения сделок",
    },
    "payments_and_tariffs": {
        "queue": "Финансовая поддержка",
        "owner": "Биллинг и счета",
    },
    "reg_status_and_suspension": {
        "queue": "Линия регистрации (ЦО)",
        "owner": "Старшие специалисты сопровождения",
    },
    "tech_and_access": {
        "queue": "Техническая поддержка (ИТ)",
        "owner": "Инженеры техподдержки",
    },
}

SAMPLE_TICKETS: list[dict[str, str]] = [
    {
        "title": "Срочная сделка",
        "text": "Срочно! Заявка REQ-4512 горит, сделка сегодня до 16:00, клиент не может подписать документы. Подскажите, что делать? Мы уже час ждём!",
    },
    {
        "title": "Приостановка регистрации",
        "text": "Добрый день! По заявке REQ-3310 пришёл статус приостановка в ЦО. Нужен разбор причины и как возобновить рассмотрение.",
    },
    {
        "title": "Оплата и счёт",
        "text": "Здравствуйте, клиент оплатил счёт по заявке REQ-1820, но оплата до сих пор не отображается. Прикладываю платёжку [FILE].",
    },
    {
        "title": "Проблема с VPN и браузером",
        "text": "Не открывается личный кабинет под VPN, в браузере ошибка при загрузке XML и не видит токен. Скриншот приложил [FILE].",
    },
    {
        "title": "Выпуск ЭП (справка)",
        "text": "Здравствуйте! Подскажите, пожалуйста, где в приложении подписи посмотреть инструкцию по выпуску ЭП для нового клиента? Заранее спасибо!",
    },
]

_TOKEN_MATCH_RE = re.compile(r"\[[A-Za-z_]+\]|[a-zа-яё0-9]+", re.IGNORECASE)
_TEXT_COL_HINTS = (
    "text",
    "text_raw",
    "message",
    "ticket",
    "description",
    "body",
    "content",
    "обращение",
    "текст",
    "сообщение",
    "описание",
)


def load_classic_config(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Загружает параметры предобработки текста для сохранённой классической модели."""
    config_path = models_dir / "classic_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Не найден файл конфигурации классической модели: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_tickets_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Загружает единый датасет тикетов и приводит типы для фильтров и графиков."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["human_escalation"] = df["human_escalation"].astype(str).str.lower().isin({"true", "1", "yes"})
    for col in ("record_id", "family_id", "text_raw", "category", "priority", "sentiment"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    return df


def load_classic_models(model_key: str = "logreg", models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Загружает 4 сохранённых sklearn-пайплайна для LogisticRegression."""
    if model_key != "logreg":
        raise ValueError(f"Неподдерживаемая классическая модель: {model_key}")
    models: dict[str, Any] = {}
    for target in TARGETS:
        path = models_dir / f"logreg_{target}.joblib"
        models[target] = joblib.load(path)
    return models


def load_rubert_models(models_dir: Path = MODELS_DIR) -> dict[str, tuple[Any, Any]]:
    """Загружает 4 отдельные модели cointegrated/rubert-tiny2 на CPU."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    bundle: dict[str, tuple[Any, Any]] = {}
    for target in TARGETS:
        model_path = models_dir / f"rubert_tiny2_{target}"
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
        model.to("cpu")
        model.eval()
        bundle[target] = (tokenizer, model)
    return bundle


def load_models(model_key: str, models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Единая точка загрузки выбранного семейства моделей."""
    if model_key == "logreg":
        return load_classic_models(model_key, models_dir=models_dir)
    if model_key == "rubert":
        return load_rubert_models(models_dir=models_dir)
    raise ValueError(f"Неизвестная модель: {model_key}")


def _build_routing(
    category: str,
    priority: str,
    escalation: str,
    sentiment: str,
    low_confidence: bool,
) -> dict[str, str]:
    info = ROUTING_QUEUES.get(
        category,
        {
            "queue": "Общая очередь поддержки",
            "owner": "Дежурный оператор",
        },
    )
    need_human = escalation == "True"
    is_high = priority == "High"
    is_negative = sentiment == "Negative"

    if low_confidence:
        sla = "Ручная проверка диспетчером"
        action = "Низкая уверенность модели: перепроверить отдел и приоритет вручную перед назначением."
    elif is_high and need_human:
        sla = "Срочно (до 15 мин)"
        action = f"Передать сразу специалисту ({info['owner']}) без шаблонного ответа."
    elif need_human or is_high:
        sla = "Повышенный контроль (до 30 мин)"
        action = f"Назначить в очередь «{info['queue']}» на специалиста."
    elif is_negative:
        sla = "Обычный SLA с эмпатией (до 1 ч)"
        action = "Клиент недоволен: ответить вежливо, подтвердить, что вопрос взят в работу."
    else:
        sla = "Стандартный SLA (до 2 ч)"
        action = "Можно ответить по шаблону 1-й линии."

    return {
        "queue": info["queue"],
        "owner": info["owner"],
        "sla": sla,
        "action": action,
    }


def extract_logreg_keywords(
    pipeline: Any,
    tfidf_text: str,
    pred_label: str,
    top_k: int = 6,
) -> list[tuple[str, float]]:
    """Возвращает слова/биграммы с наибольшим положительным вкладом в прогноз LogisticRegression."""
    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    classes = [str(c) for c in clf.classes_]
    if pred_label not in classes:
        return []

    class_idx = classes.index(pred_label)
    if clf.coef_.shape[0] == 1:
        weights = clf.coef_[0] if class_idx == 1 else -clf.coef_[0]
    else:
        weights = clf.coef_[class_idx]

    vec = vectorizer.transform([tfidf_text])
    indices = vec.indices
    data = vec.data

    scored: list[tuple[str, float]] = []
    for idx, val in zip(indices, data):
        score = float(val * weights[idx])
        if score > 0:
            scored.append((str(feature_names[idx]), round(score, 4)))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def highlight_keywords_html(text: str, keywords: list[tuple[str, float]]) -> str:
    """Аккуратно подсвечивает найденные слова/плейсхолдеры в исходном тексте."""
    escaped = html.escape(text)
    if not keywords:
        return escaped.replace("\n", "<br>")

    # Уникальные отдельные токены и плейсхолдеры из найденных униграмм и биграмм.
    token_set: set[str] = set()
    placeholder_keys: set[str] = set()
    raw_placeholder_map = {
        "[req]": re.compile(r"\bREQ-[A-Za-z0-9]+\b", re.IGNORECASE),
        "[user]": re.compile(r"\bU-\d+\b"),
        "[acc]": re.compile(r"\bACC-\d+\b"),
        "[operator]": re.compile(r"\bОператор-\d+\b", re.IGNORECASE),
    }
    for phrase, _ in keywords:
        low_phrase = phrase.lower().replace("ё", "е")
        for tok in _TOKEN_MATCH_RE.findall(low_phrase):
            if tok in raw_placeholder_map:
                placeholder_keys.add(tok)
            if len(tok) >= 2:
                token_set.add(tok)

    if not token_set:
        return escaped.replace("\n", "<br>")

    def _repl(match: re.Match[str]) -> str:
        word = match.group(0)
        norm = word.lower().replace("ё", "е")
        if norm in token_set:
            return f'<mark class="kw-mark">{word}</mark>'
        return word

    highlighted = _TOKEN_MATCH_RE.sub(_repl, escaped)
    for key in sorted(placeholder_keys):
        highlighted = raw_placeholder_map[key].sub(lambda m: f'<mark class="kw-mark">{m.group(0)}</mark>', highlighted)
    return highlighted.replace("\n", "<br>")


def _predict_classic_batch(
    texts: list[str],
    models: dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> tuple[dict[str, list[str]], dict[str, list[dict[str, float]]], dict[str, list[list[tuple[str, float]]]]]:
    cfg = load_classic_config(models_dir=models_dir)
    remove_stopwords = bool(cfg.get("remove_stopwords", True))
    keep_negations = bool(cfg.get("keep_negations", True))
    tfidf_texts = [
        normalize_for_tfidf(t, remove_stopwords=remove_stopwords, keep_negations=keep_negations)
        for t in texts
    ]
    preds: dict[str, list[str]] = {}
    probs: dict[str, list[dict[str, float]]] = {}
    keywords: dict[str, list[list[tuple[str, float]]]] = {}

    for target in TARGETS:
        pipe = models[target]
        classes = [str(c) for c in pipe.classes_]
        proba_matrix = pipe.predict_proba(tfidf_texts)
        pred_indices = np.argmax(proba_matrix, axis=1)
        pred_labels = [classes[i] for i in pred_indices]

        preds[target] = pred_labels
        probs[target] = [
            {cls: round(float(p), 4) for cls, p in zip(classes, row)}
            for row in proba_matrix
        ]
        keywords[target] = [
            extract_logreg_keywords(pipe, tfidf_t, lbl, top_k=6)
            for tfidf_t, lbl in zip(tfidf_texts, pred_labels)
        ]

    return preds, probs, keywords


def _predict_rubert_batch(
    texts: list[str],
    models: dict[str, tuple[Any, Any]],
    batch_size: int = 32,
    max_len: int = 128,
) -> tuple[dict[str, list[str]], dict[str, list[dict[str, float]]], dict[str, list[list[tuple[str, float]]]]]:
    import torch

    clean_texts = [normalize_for_transformer(t) for t in texts]
    preds: dict[str, list[str]] = {}
    probs: dict[str, list[dict[str, float]]] = {}
    keywords: dict[str, list[list[tuple[str, float]]]] = {t: [[] for _ in texts] for t in TARGETS}

    with torch.no_grad():
        for target in TARGETS:
            tokenizer, model = models[target]
            id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
            ordered_labels = [id2label[i] for i in sorted(id2label)]

            target_preds: list[str] = []
            target_probs: list[dict[str, float]] = []

            for start in range(0, len(clean_texts), batch_size):
                chunk = clean_texts[start : start + batch_size]
                encoded = tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                logits = model(**encoded).logits
                proba = torch.softmax(logits, dim=-1).cpu().numpy()
                for row in proba:
                    idx = int(np.argmax(row))
                    target_preds.append(id2label[idx])
                    target_probs.append(
                        {lbl: round(float(p), 4) for lbl, p in zip(ordered_labels, row)}
                    )

            preds[target] = target_preds
            probs[target] = target_probs

    return preds, probs, keywords


def predict_batch(
    texts: list[str],
    model_key: str,
    models: dict[str, Any] | None = None,
    confidence_threshold: float = 0.55,
) -> tuple[list[dict[str, Any]], float]:
    """Предсказывает все 4 признака для списка обращений. Возвращает (результаты, мс)."""
    if not texts:
        return [], 0.0

    bundle = models if models is not None else load_models(model_key)
    start = time.perf_counter()

    if model_key == "logreg":
        preds, probs, keywords = _predict_classic_batch(texts, bundle)
    elif model_key == "rubert":
        preds, probs, keywords = _predict_rubert_batch(texts, bundle)
    else:
        raise ValueError(f"Неизвестная модель: {model_key}")

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    results: list[dict[str, Any]] = []

    for i in range(len(texts)):
        labels = {t: preds[t][i] for t in TARGETS}
        task_probs = {t: probs[t][i] for t in TARGETS}
        task_conf = {t: max(task_probs[t].values()) for t in TARGETS}
        # Для маршрутизации важнее всего уверенность в категории, приоритете и эскалации.
        main_conf = min(task_conf["category"], task_conf["priority"], task_conf["human_escalation"])
        avg_conf = float(np.mean([task_conf[t] for t in TARGETS]))
        low_confidence = main_conf < confidence_threshold
        routing = _build_routing(
            category=labels["category"],
            priority=labels["priority"],
            escalation=labels["human_escalation"],
            sentiment=labels["sentiment"],
            low_confidence=low_confidence,
        )
        results.append(
            {
                "labels": labels,
                "probs": task_probs,
                "task_confidence": task_conf,
                "confidence": round(main_conf, 4),
                "avg_confidence": round(avg_conf, 4),
                "low_confidence": low_confidence,
                "routing": routing,
                "keywords": {t: keywords[t][i] for t in TARGETS},
            }
        )

    return results, round(elapsed_ms, 2)


def predict_single(
    text: str,
    model_key: str,
    models: dict[str, Any] | None = None,
    confidence_threshold: float = 0.55,
) -> dict[str, Any]:
    """Предсказание для одного обращения с временем ответа в миллисекундах."""
    results, elapsed_ms = predict_batch(
        [text],
        model_key=model_key,
        models=models,
        confidence_threshold=confidence_threshold,
    )
    item = results[0]
    item["latency_ms"] = elapsed_ms
    item["model_key"] = model_key
    item["model_name"] = MODEL_DISPLAY_NAMES[model_key]
    if model_key == "rubert":
        item["text_normalized"] = normalize_for_transformer(text)
    else:
        cfg = load_classic_config()
        item["text_normalized"] = normalize_for_tfidf(
            text,
            remove_stopwords=bool(cfg.get("remove_stopwords", True)),
            keep_negations=bool(cfg.get("keep_negations", True)),
        )
    return item


def build_sample_csv_bytes() -> bytes:
    """Формирует небольшой готовый CSV для проверки пакетного режима."""
    rows = [
        {"ticket_id": "DEMO-101", "text": SAMPLE_TICKETS[0]["text"]},
        {"ticket_id": "DEMO-102", "text": SAMPLE_TICKETS[1]["text"]},
        {"ticket_id": "DEMO-103", "text": SAMPLE_TICKETS[2]["text"]},
        {"ticket_id": "DEMO-104", "text": SAMPLE_TICKETS[3]["text"]},
        {"ticket_id": "DEMO-105", "text": SAMPLE_TICKETS[4]["text"]},
        {
            "ticket_id": "DEMO-106",
            "text": "Добрый день! Заявка REQ-8821 отклонена, хотя все подписи на месте. Клиент недоволен, просит срочно разобраться.",
        },
        {
            "ticket_id": "DEMO-107",
            "text": "Спасибо большое за прошлую помощь! Подскажите, какой тариф выбрать для регулярной подачи заявок?",
        },
        {
            "ticket_id": "DEMO-108",
            "text": "Не удаётся войти на платформу после смены пароля, выдаёт ошибку доступа. Помогите, пожалуйста.",
        },
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")


def read_csv_safe(raw_bytes: bytes) -> tuple[pd.DataFrame | None, str | None, str | None]:
    """Безопасно читает CSV в разных кодировках и разделителях без исключений наружу."""
    if not raw_bytes or not raw_bytes.strip():
        return None, None, "Файл пуст. Загрузите CSV-файл с заголовками и строками обращений."
    if b"\x00" in raw_bytes:
        return None, None, "Файл не похож на текстовый CSV (обнаружены бинарные байты). Проверьте формат файла."

    last_error = ""
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            text = raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            last_error = f"не подходит кодировка {encoding}"
            continue

        if not text.strip():
            return None, None, "Файл не содержит текста."

        for sep in (",", ";", "\t"):
            try:
                df = pd.read_csv(io.StringIO(text), sep=sep)
            except Exception as exc:
                last_error = str(exc)
                continue

            if df.empty:
                return None, encoding, "CSV прочитан, но в нём нет строк с обращениями."
            # Если выбран неподходящий разделитель, pandas часто склеивает всё в одну колонку.
            if df.shape[1] == 1:
                header = str(df.columns[0])
                other_seps = [s for s in (",", ";", "\t") if s != sep]
                if any(s in header for s in other_seps):
                    continue
            return df, encoding, None

    return (
        None,
        None,
        "Не удалось прочитать CSV. Проверьте кодировку (UTF-8 или Windows-1251) и разделитель (`,` или `;`)."
        + (f" Детали: {last_error}" if last_error else ""),
    )


def detect_text_column(df: pd.DataFrame) -> str | None:
    """Находит вероятную текстовую колонку в загруженном CSV."""
    if df is None or df.empty:
        return None

    columns = [str(c) for c in df.columns]
    lowered = {c: c.strip().lower() for c in columns}

    for hint in _TEXT_COL_HINTS:
        for col, low in lowered.items():
            if low == hint or hint in low:
                return col

    # Резервный вариант: строковая колонка с самой большой средней длиной значений.
    best_col: str | None = None
    best_len = 0.0
    for col in columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        non_null = series.dropna().astype(str).str.strip()
        if non_null.empty:
            continue
        avg_len = float(non_null.str.len().mean())
        if avg_len > best_len:
            best_len = avg_len
            best_col = col
    return best_col
