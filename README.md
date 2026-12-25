# Автоматическая маршрутизация и приоритизация обращений в техподдержку

> [!IMPORTANT]
> **Внимание:** для полноценной работы приложения при локальном запуске нужно дополнительно скачать веса `rubert-tiny2` из [Releases](#загрузка-весов-rubert-tiny2)  из-за ограничения GitHub на размер файла (100 МБ) их не удалось загрузить в сам репозиторий. Без них работает только `LogisticRegression`. В Docker-образе веса скачиваются автоматически при сборке.

Итоговый аттестационный проект. Веб-приложение и ноутбук для разбора входящих обращений в техподдержку B2B-платформы электронной регистрации и электронной подписи (ЭП).

## Описание задачи

Операторам техподдержки приходится вручную читать первое сообщение клиента, определять отдел, срочность, необходимость подключения специалиста и настроение клиента. Модель помогает ускорить первичную маршрутизацию:

- **category** (5 классов): `ep_issuance_and_app`, `filing_and_signing`, `payments_and_tariffs`, `reg_status_and_suspension`, `tech_and_access`
- **priority** (3 класса): `High`, `Medium`, `Low`
- **human_escalation** (`True` / `False`): нужен ли разбор специалистом или можно ответить шаблоном / на 1-й линии
- **sentiment** (3 класса): `Negative`, `Neutral`, `Positive` (подсказка оператору о настроении клиента)

## Данные

- `data/tickets_real.jsonl` — исходные обезличенные обращения (458 строк)
- `data/tickets_real.csv` — подготовленная таблица с очищенным текстом и фолдами (`fold`) для 5-fold `StratifiedGroupKFold` (458 × 11)
- `src/preprocessing.py` — функции предобработки текста для `TF-IDF` и `rubert-tiny2` (конфиг классических моделей лежит в `models/classic_config.json`)

## Модели

В папке `models/` сохранены две модели для приложения и артефакты оценки:

- `rubert_tiny2_*` — 4 модели `cointegrated/rubert-tiny2` (основная модель; веса не хранятся в Git из-за ограничения GitHub на размер файла в 100 МБ — см. раздел ниже)
- `logreg_*.joblib` — 4 пайплайна `TF-IDF (1, 2)` + `LogisticRegression` (быстрый режим с подсветкой слов)
- `classic_config.json` и CSV-таблицы метрик

Обучение и сравнение моделей (включая `SGDClassifier`, `LinearSVC` и базовые стратегии) выполнены в `notebooks/support_ticket_routing.ipynb`.

## Веб-приложение (Streamlit)

Реализовано 3 экрана в формате рабочего места техподдержки:

1. **Диспетчер обращений** (`app/pages/dispatcher.py`)
   - одиночный разбор текста с быстрыми примерами, карточкой маршрутизации, порогом уверенности, подсветкой ключевых слов для `LogisticRegression` и кнопкой «Взять в очередь»
   - пакетный разбор CSV (поддержка UTF-8/UTF-8-SIG/Windows-1251 и `,`/`;`/`\t`, проверка пустых/битых/бинарных файлов, скачивание примера, фильтры, выгрузка размеченного CSV)
2. **Очередь и нагрузка** (`app/pages/queue.py`)
   - единая очередь (458 исторических тикетов + добавленные за сессию), фильтры, поиск по тексту/ID, KPI и графики нагрузки по отделам, приоритетам и эскалациям
3. **Качество моделей** (`app/pages/models.py`)
   - сводное сравнение моделей и простейших моделей для сравнения, заметка об ограничениях, интерактивная матрица ошибок, а также сворачиваемые разделы с метриками по классам, сравнением предобработки, важными словами `LogisticRegression` и примерами ошибок

## Структура проекта

```text
.
├── app/
│   ├── streamlit_app.py        # точка входа и навигация
│   ├── ui_helpers.py           # состояние сессии, стили, сайдбар
│   └── pages/
│       ├── dispatcher.py       # экран «Диспетчер обращений»
│       ├── queue.py            # экран «Очередь и нагрузка»
│       └── models.py           # экран «Качество моделей»
├── data/
│   ├── tickets_real.jsonl      # обезличенные обращения (458)
│   └── tickets_real.csv        # таблица с фолдами и очищенным текстом (458 × 11)
├── models/                     # logreg_*.joblib, classic_config.json, таблицы метрик (rubert_tiny2_* скачиваются отдельно)
├── notebooks/
│   └── support_ticket_routing.ipynb
├── src/
│   ├── preprocessing.py        # очистка текста для TF-IDF и rubert-tiny2
│   └── inference.py            # загрузка моделей, прогноз, правила маршрутизации, чтение CSV
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Загрузка весов `rubert-tiny2`

Из-за ограничения GitHub на размер файла (100 МБ) веса 4 моделей `rubert-tiny2` вынесены в [Releases](https://github.com/lodinis/course-attest-final/releases) (тег `models-v1`). Чтобы загрузить их, выполните из корня репозитория:

```bash
curl -L -o rubert_tiny2_models.tar.gz \
  https://github.com/lodinis/course-attest-final/releases/download/models-v1/rubert_tiny2_models.tar.gz
tar -xzf rubert_tiny2_models.tar.gz -C models/
rm rubert_tiny2_models.tar.gz
```

После распаковки в `models/` должны появиться 4 папки: `rubert_tiny2_category`, `rubert_tiny2_human_escalation`, `rubert_tiny2_priority`, `rubert_tiny2_sentiment`.

Без этого шага приложение также работает — достаточно в боковой панели выбрать модель `LogisticRegression` (её файлы уже есть в репозитории).

## Запуск локально

Требуется Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

При первом запуске `LogisticRegression` автоматически загрузится словарь русских стоп-слов NLTK (`stopwords`). Приложение откроется по адресу `http://localhost:8501`.

## Запуск в Docker (CPU)

При сборке образа веса `rubert-tiny2` скачиваются автоматически из [Releases](https://github.com/lodinis/course-attest-final/releases) (при необходимости адрес можно переопределить через `--build-arg MODELS_URL=...`).

```bash
docker build -t support-ticket-routing .
docker run --rm -p 8501:8501 support-ticket-routing
```

В Docker-образе сразу включена CPU-сборка PyTorch и словарь NLTK `stopwords`, поэтому контейнер работает без доступа к сети. После запуска интерфейс доступен по адресу `http://localhost:8501`.

## Ноутбук

Полный цикл (загрузка данных, EDA, кросс-валидация, обучение классических моделей и `rubert-tiny2`, замер скорости на CPU, разбор ошибок и сохранение моделей и отчётов) находится в `notebooks/support_ticket_routing.ipynb`.
