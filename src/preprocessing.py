"""Единые функции нормализации текста для ноутбука и Streamlit-приложения."""

from __future__ import annotations

import re
from functools import lru_cache

# Порядок важен: сначала более специфичные шаблоны, потом общие пробелы.
_PLACEHOLDER_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bREQ-[A-Za-z0-9]+\b", re.IGNORECASE), "[REQ]"),
    (re.compile(r"\bU-\d+\b"), "[USER]"),
    (re.compile(r"\bACC-\d+\b"), "[ACC]"),
    (re.compile(r"\bОператор-\d+\b", re.IGNORECASE), "[OPERATOR]"),
]

_MULTISPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTINEWLINE_RE = re.compile(r"\n{2,}")
_TOKEN_RE = re.compile(r"\[[A-Za-z_]+\]|[a-zа-яё0-9]+", re.IGNORECASE)

# Отрицания и важные для техподдержки маркеры, которые есть в NLTK stopwords.
_KEEP_NEGATIONS = {"не", "нет", "ни", "ничего", "никогда", "без", "нельзя", "но", "уже", "только"}


def replace_placeholders(text: str) -> str:
    """Заменяет числовые/кодовые ID сущностей на единые плейсхолдеры."""
    result = text or ""
    for pattern, repl in _PLACEHOLDER_PATTERNS:
        result = pattern.sub(repl, result)
    return result


@lru_cache(maxsize=2)
def get_ru_stopwords(keep_negations: bool = True) -> frozenset[str]:
    """Возвращает русские стоп-слова NLTK (при первом вызове скачивает словарь)."""
    import nltk
    from nltk.corpus import stopwords

    try:
        words = set(stopwords.words("russian"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = set(stopwords.words("russian"))

    if keep_negations:
        words -= _KEEP_NEGATIONS
    return frozenset(words)


def normalize_for_tfidf(
    text: str,
    remove_stopwords: bool = False,
    keep_negations: bool = True,
) -> str:
    """Нормализация для TF-IDF + линейных моделей (без лемматизации SpaCy)."""
    result = replace_placeholders(str(text)).lower().replace("ё", "е")
    tokens = _TOKEN_RE.findall(result)
    if remove_stopwords:
        stop_words = get_ru_stopwords(keep_negations=keep_negations)
        tokens = [tok for tok in tokens if tok not in stop_words]
    return " ".join(tokens)


def normalize_for_transformer(text: str) -> str:
    """Минимальная очистка для cointegrated/rubert-tiny2 (регистр и эмоции сохраняются)."""
    result = replace_placeholders(str(text))
    result = result.replace("\r\n", "\n").replace("\r", "\n")
    result = _MULTISPACE_RE.sub(" ", result)
    result = _MULTINEWLINE_RE.sub("\n", result)
    return "\n".join(line.strip() for line in result.split("\n")).strip()
