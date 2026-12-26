# Ассистент диспетчера городского транспорта

Курсовая работа по дисциплине «Системы искусственного интеллекта и машинное обучение».
Веб-приложение на Streamlit: LLM (GigaChat-3-Ultra или локальная Qwen3.5-4B), RAG по регламентам,
три агента на LangGraph и пять обученных ML-моделей.

## Структура

```
app.py                  веб-интерфейс (Streamlit)
eval_scenarios.py       прогон 22 демонстрационных сценариев и расчёт метрик качества
eval_parts.py           отдельная проверка поиска по базе знаний и промпта маршрутизации
assistant/
  config.py             пути и настройки
  llm.py                GigaChat / локальная модель, правило выбора
  chains.py             промпты цепочек по фреймворкам RTF, RACE, TRACE
  tools.py              описания инструментов (JSON Schema) для function calling
  agents.py             агенты RagAgent, MLAgent, DataAgent, граф LangGraph, контекстные окна, самопроверка
  rag.py                база знаний: FAISS + BM25, загрузка файлов и веб-страниц
  ml_tools.py           ML-модели как инструменты (прогноз, классификация, видео, кластер, рекомендации)
  external.py           погода (Open-Meteo), таблицы, справочник маршрутов
  speech.py             распознавание (faster-whisper) и синтез речи (Silero)
  log.py                журнал запросов logs/requests.jsonl
  api_log.py            API-трейс: сырые запросы и ответы LLM, внешних сервисов и моделей
ml/
  common.py             общие функции, SEED = 42
  model_a_traffic.py    А: прогноз интенсивности движения (табличные данные)
  model_b_text.py       Б: классификация сообщений об инцидентах (NLP)
  model_v_image.py      В: классификация кадров дорожной камеры (изображения)
  model_g_clusters.py   Г: кластеризация суточных профилей загрузки
  model_d_recsys.py     Д: рекомендация маршрутов пассажирам
  make_messages.py      генерация датасета сообщений для Б
  make_trips.py         генерация поездок пассажиров для Д
  make_demo_files.py    демонстрационные файлы (видео, фото, таблицы, голос)
data/
  raw/                  исходные датасеты (в репозиторий не входят, ссылки ниже)
  knowledge_base/       документы для RAG
  faiss_index/          векторный индекс
models/                 обученные модели
reports/                таблицы метрик и рисунки
demo/                   файлы для демонстрации
logs/                   логи обучения; при работе - журнал запросов, API-трейс, диалоги
```

## Установка

Python 3.12.

```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Ключ GigaChat: скопировать `.env.example` в `.env` и вписать `GIGACHAT_CREDENTIALS`.
Без ключа всё работает на локальной модели.

Локальная модель скачивается с Hugging Face при первом запуске
(`unsloth/Qwen3.5-4B-GGUF`, файл Q4_K_M, около 2,7 ГБ).

## Данные

Обученные модели лежат в `models/`, поэтому для запуска приложения датасеты не нужны. Для повторного обучения
их нужно скачать в `data/raw/`:

- [Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) (UCI) -
  файл `data/raw/Metro_Interstate_Traffic_Volume.csv`;
- [Traffic-Net](https://github.com/OlafenwaMoses/Traffic-Net) (4 класса: ДТП, пожар, плотный поток, свободная дорога) -
  папка `data/raw/trafficnet_dataset_v1/` с `train` и `test`.

Сообщения диспетчеру и поездки пассажиров генерируются скриптами `ml/make_messages.py` и `ml/make_trips.py`.

Видео `demo/mkad_kashirskoe.webm`: автор Artyom Svetlov, Wikimedia Commons, CC BY 4.0.

## Промпты

Диспетчер пишет обычный вопрос, программа подставляет его в шаблон из `assistant/chains.py`. Шаблоны собраны
по фреймворкам: RTF (роль, задача, формат) для коротких служебных запросов, RACE (роль, действие, контекст,
ожидаемый результат) для объяснений, TRACE (задача, роль, аудитория, контекст, пример) для ответов диспетчеру.
Приёмы: few-shot в маршрутизации, уточняющий вопрос, если в запросе не хватает данных, и самопроверка: код ищет
в ответе номера пунктов и сроки, которых нет в документах, а модель исправляет ошибки. Все шаблоны показаны на
вкладке «Промпты».

Если ML-модель не уверена (вероятность класса ниже 0,5 для сообщения и 0,6 для кадра), ассистент пишет об этом и
ищет регламенты сразу по двум самым вероятным классам.

## Как инструменты передаются в модель

1. Описания функций (`assistant/tools.py`) уходят в GigaChat в поле `functions` запроса.
2. Модель отвечает `function_call`: имя функции и аргументы.
3. Функцию выполняет наш код (ML-модель, Open-Meteo или справочник маршрутов).
4. Результат отправляется обратно сообщением с `role: function`, и модель пишет ответ.

Все эти запросы и ответы видны целиком на вкладке «API-трейс». Там же отдельно показаны вход и выход каждой
ML-модели, эмбеддингов, распознавания и синтеза речи. Ключи и токены в трейсе заменены на `***`.

## Обучение моделей

Каждый скрипт печатает метрики, сохраняет модель в `models/`, таблицы в `reports/tables/`, рисунки в `reports/figures/`.

```
python -m ml.make_messages
python -m ml.make_trips
python -m ml.model_a_traffic
python -m ml.model_b_text
python -m ml.model_v_image
python -m ml.model_g_clusters
python -m ml.model_d_recsys
python -m ml.make_demo_files
```

База знаний (с загрузкой текста ПДД с сайта garant.ru):

```
python -m assistant.rag --build --pdd
```

## Запуск

```
streamlit run app.py
```

Проверка на демонстрационных сценариях:

```
python eval_scenarios.py --llm Локальная
python eval_scenarios.py --llm GigaChat
```

Результаты: `reports/tables/eval_local.csv`, `eval_gigachat.csv`, `eval_summary.csv`.

Поиск по базе знаний и маршрутизация с примерами и без них:

```
python eval_parts.py rag
python eval_parts.py router gigachat
```
