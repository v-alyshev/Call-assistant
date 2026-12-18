# Semantic Intent Classification

Автор модуля: Олег.

## Назначение

Определение намерения клиента по тексту реплики
для формирования подсказок оператору.

Модель: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli.

Используется zero-shot NLI-классификация без
дополнительного обучения модели.

## Поддерживаемые интенты

| Intent | Назначение |
|---|---|
| cancel | Отказ от услуги |
| price | Недовольство стоимостью |
| other | Остальные намерения |

## Установка

Python 3.12, uv.

В существующем серверном окружении:

    uv pip install --python .venv/bin/python -r requirements.txt

Установка CPU-версии PyTorch:

    uv pip install --python .venv/bin/python "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu

Остальные зависимости:

    uv pip install --python .venv/bin/python -r requirements-slm.txt

При первом запуске модель скачивается с Hugging Face.
Необходим доступ к интернету или локальный кеш модели.

## Запуск

    SLM_THREADS=6 .venv/bin/python emr.py

Количество потоков можно менять через SLM_THREADS.
GPU для классификации не требуется.

## Архитектура

- intent_classifier.py: классификация текста.
- intent_service.py: асинхронный сервис модели.
- emr.py: интеграция с правилами и FastAPI.
- demo_rules.json: семантические правила.

Модель загружается один раз при запуске сервера.
Инференс выполняется в отдельном рабочем потоке.
Реплики оператора не классифицируются.

Поддерживаются /api/phrase и /api/analyze.

## Семантические правила

Пример условия:

    "trigger": {
        "client_intents": ["cancel"]
    }

Совместное условие intent и PAD:

    "trigger": {
        "client_intents": ["cancel"],
        "client_emotion_pre": {
            "pleasure_max": -0.2,
            "arousal_min": 0.2
        }
    }

Все заданные условия объединяются через логическое И.
Существующие правила с client_keywords поддерживаются.

При наличии emotional_rules.json сервер загружает его,
а не обновленный demo_rules.json.
Существующие рабочие правила требуют миграции.

## Тестирование

Без запущенного сервера:

    .venv/bin/python test_intents.py
    .venv/bin/python test_intents_extended.py
    .venv/bin/python test_intents_holdout.py

С запущенным локальным сервером:

    .venv/bin/python test_integration.py
    .venv/bin/python test_analyze.py

HTTP-тесты изменяют статистику рабочих правил.
Не запускать их на сервере с рабочими данными.

## Результаты

- Holdout accuracy: 80%.
- Holdout Macro F1: 80.17%.
- Mean CPU inference: 266.2 ms.
- Mean client HTTP latency: 255.6 ms.
- Integration tests: 19/19.

Оборудование: Intel Core i7-13650HX, 6 P-ядер.

Подробные эксперименты: SLM_EXPERIMENTS.md.

## Ограничения

Модель является исследовательским прототипом.
Проверена на синтетических русскоязычных репликах.
Обработка нескольких звонков требует нагрузочных тестов.
Запросы к модели выполняются последовательно.
При ошибке загрузки модели сервер не запускается.

## Comparison with original EMR

Baseline commit: e134591.

On 30 held-out synthetic utterances:

| Metric | Original EMR | Semantic EMR |
|---|---:|---:|
| Accuracy | 36.67% | 80.00% |
| Macro F1 | 23.15% | 80.17% |
| Mean HTTP latency | 1.33 ms | 279.84 ms |
| Errors | 19 | 6 |

Accuracy improvement: +43.33 percentage points.
Error reduction: 68.42%.

The model runs entirely on CPU.

Benchmark: benchmark_baseline.py.
Raw measurements: baseline_results.json.
Full research report: SLM_EXPERIMENTS.md.

## Historical benchmarks

- benchmark_affinity.py: CPU affinity measurements.
- benchmark_intents.py: PyTorch thread measurements.
- benchmark_labels.py: historical label tuning.
- benchmark_thresholds.py: threshold grid search.

benchmark_labels.py was used with an earlier classifier
version. Its results are documented in SLM_EXPERIMENTS.md.
Running it with v5 does not reproduce the original experiment.
