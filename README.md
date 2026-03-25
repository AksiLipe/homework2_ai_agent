# Sem 2 HW1: ML API + LLM API + Agent

Проект закрывает все части задания:

1. API для ML-модели (Iris classifier) на FastAPI.
2. Тесты для API на PyTest.
3. CI для автозапуска тестов в GitHub Actions.
4. API для LLM (через локальный Ollama).
5. Скрипт сравнения легковесных LLM по простым метрикам.
6. Простой LLM-агент (чат + калькулятор-инструмент).

## Структура

- `app/main.py` - FastAPI-приложение
- `app/schemas.py` - Pydantic-модели
- `ml/model.py` - обучение и получение ML-модели
- `tests/test_api.py` - тесты API
- `.github/workflows/tests.yml` - CI
- `scripts/evaluate_llms.py` - сравнение LLM
- `agent/simple_agent.py` - агент

## Установка

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск API

```bash
uvicorn app.main:app --reload
```

Документация:
- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

## Примеры запросов

### ML endpoint

`POST /predict`

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

### LLM endpoint

`POST /llm/generate`

```json
{
  "prompt": "Объясни, что такое FastAPI в 2 предложениях",
  "model": "llama3.2:1b"
}
```

## Локальный LLM (Ollama)

Установите Ollama и скачайте модели:

```bash
ollama pull llama3.2:1b
ollama pull qwen2.5:1.5b
ollama pull phi3:mini
```

## Тесты

```bash
pytest -q
```

## Сравнение LLM

```bash
python scripts/evaluate_llms.py
```

Скрипт считает:
- `score` (доля корректных ответов на базовые вопросы),
- `hallucination_risk_proxy` (1 - score).

## Агент

```bash
python agent/simple_agent.py
```

Команды:
- обычный вопрос -> отправляется в LLM
- `calc: 2 + 2 * 10` -> локальный калькулятор-инструмент

## Отчет

Заполните `REPORT.md` для сдачи в ЦОР.
