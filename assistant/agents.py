"""Агенты и оркестратор.

Три агента: навигатор по базе знаний (RAG), агент ML-моделей, агент внешних данных. Каждый агент - это LLM,
набор инструментов и логика выбора инструмента. Агент работает по циклу ReAct: рассуждение (какой инструмент
нужен) -> действие (вызов) -> наблюдение (результат возвращается в LLM). Оркестратор - граф LangGraph:
router -> (ml_agent | rag_agent | data_agent | chat) -> [rag_agent] -> final.
"""
import json
import re
import time
from datetime import datetime, timedelta
from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, trim_messages
from langgraph.graph import END, START, StateGraph

from assistant import api_log, chains, external, ml_tools, tools
from assistant.config import DEFAULT_CITY, DIALOG_WINDOW, SITUATION_WINDOW
from assistant.llm import NAMES, choose, get_llm
from assistant.log import log_request
from assistant.ml_tools import WEEKDAY_NAMES

WEEKDAYS = {"понедельник": 0, "вторник": 1, "среду": 2, "четверг": 3, "пятницу": 4, "субботу": 5, "воскресенье": 6}
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
          "ноября", "декабря"]
HOLIDAYS = {(1, d) for d in range(1, 9)} | {(2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4)}  # праздники РФ
# Результат модели -> в каком документе искать регламент и с каким запросом
REGULATIONS = {
    "ДТП": ("01_", "действия диспетчера при ДТП, пострадавшие, объезд, резервный автобус"),
    "возгорание": ("07_", "возгорание, пожар, высадка пассажиров, 112, объезд"),
    "плотный поток (затор)": ("02_", "затор, задержка рейса, резервный автобус, интервалы"),
    "Затор": ("02_", "затор, задержка рейса, резервный автобус, интервалы"),
    "Поломка ТС": ("04_", "сход с линии, неисправность, техпомощь, резервный автобус"),
    "Дорожные работы": ("05_", "дорожные работы, перекрытие, схема объезда, временная остановка"),
    "Погодные условия": ("06_", "неблагоприятные погодные условия, гололёд, снегопад, скорость"),
    "Неисправность инфраструктуры": ("03_", "неисправность светофора, контактной сети, остановки"),
    "свободное движение": ("08_", "уровни загрузки магистрали, обычный режим"),
    "пиковая": (("08_", "02_"), "пиковая загрузка, затор, резерв, час пик"),
    "высокая": (("08_", "02_"), "высокая загрузка, контроль интервалов, резерв"),
    "средняя": ("08_", "уровни загрузки магистрали"), "низкая": ("08_", "уровни загрузки магистрали, плановые работы"),
    "рекомендации": ("09_", "информирование пассажиров, альтернативные маршруты"),
    "кластер": ("08_", "типы дней, профиль загрузки, нетипичный день"),
}


class Window:
    """Контекстное окно: хранит все сообщения, а в модель передаются последние k (trim_messages)."""
    def __init__(self, k):
        self.k = k
        self.messages = []

    def add(self, message):
        self.messages.append(message)

    def last(self, **kw):
        return trim_messages(self.messages, max_tokens=self.k, token_counter=len, strategy="last", **kw)

    def clear(self):
        self.messages = []


class State(TypedDict, total=False):
    question: str
    attachment: dict
    mode: str
    history: list
    situation: str
    intent: str
    agent: str
    tool: str
    ml: dict
    data: dict
    explanation: str
    sources: list
    call: list
    asked: str
    answer: str
    trace: list


def parse_when(text, now=None):
    """Дата и час из текста: «завтра в 8 утра», «в пятницу в 17:30», «15 декабря», «вечером»."""
    now = now or datetime.now()
    t = text.lower()
    day = now.date()
    if "послезавтра" in t:
        day += timedelta(days=2)
    elif "завтра" in t:
        day += timedelta(days=1)
    for name, wd in WEEKDAYS.items():
        if re.search(rf"\bв?о?\s{name}", t):
            day = now.date() + timedelta(days=(wd - now.weekday()) % 7 or 7)
    m = re.search(r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + ")", t)
    if m:
        day = day.replace(month=MONTHS.index(m[2]) + 1, day=int(m[1]))
    m = re.search(r"\b(\d{1,2}):(\d{2})\b", t) or re.search(r"\bв\s+(\d{1,2})\s*(час|ч\b|утра|вечера|дня|ночи)", t)
    if m:
        hour = int(m[1])
        if ("вечер" in t or "дня" in t) and hour < 12:
            hour += 12
    elif "утр" in t:
        hour = 8
    elif "днём" in t or "днем" in t:
        hour = 13
    elif "вечер" in t:
        hour = 17
    elif "ночь" in t or "ночью" in t:
        hour = 2
    else:
        hour = now.hour if day == now.date() else 8
    return datetime(day.year, day.month, day.day, min(hour, 23))


def names_day(text):
    """Назван ли день словом: «завтра», «в пятницу»."""
    t = text.lower()
    return "завтра" in t or any(re.search(rf"\s{d}\b", t) for d in WEEKDAYS)


def has_when(text):
    """Назван ли в запросе день или время."""
    t = text.lower()
    return bool(re.search(r"\d|сегодня|завтра|сейчас|утр|дн[её]м|вечер|ноч", t) or any(d in t for d in WEEKDAYS))


def weather_from_text(text):
    """Если диспетчер сам назвал погоду («при снегопаде»), берём её, иначе вернём None."""
    t = text.lower()
    if re.search(r"снег|метел|гололёд|гололед", t):
        return {"weather": "снег", "temp_c": -5.0, "rain_1h": 0.0, "clouds_all": 90, "источник": "из запроса"}
    if re.search(r"дожд|ливен|ливн", t):
        return {"weather": "дождь", "temp_c": 10.0, "rain_1h": 2.0, "clouds_all": 90, "источник": "из запроса"}
    if "туман" in t:
        return {"weather": "туман", "temp_c": 5.0, "rain_1h": 0.0, "clouds_all": 90, "источник": "из запроса"}
    if re.search(r"ясн|солнечн", t):
        return {"weather": "ясно", "temp_c": 15.0, "rain_1h": 0.0, "clouds_all": 5, "источник": "из запроса"}
    return None


def pick(out, options):
    """Вариант из ответа LLM: берём, только если назван ровно один (модель иногда пересказывает весь список)."""
    found = [o for o in options if re.search(rf"\b{o}\b", out.lower())]
    return found[0] if len(found) == 1 else None


def find_errors(answer, material, ml=None):
    """Самопроверка ответа кодом: номера пунктов и сроки должны быть в исходных данных, прогноз - назван."""
    text = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", answer)  # «5 591» -> «5591»
    errors = []
    clauses = re.findall(r"(?:\bпп?\.|пункт\w*)\s*(\d+(?:\.\d+)*)", text)
    for brackets in re.findall(r"\(([^)]*)\)", text):  # «(п. 1.2, 3.1)» или «(1.2, 3.1)» без слова «пункт»
        if "п." in brackets or re.fullmatch(r"[\d.,;\s–-]+", brackets):
            clauses += re.findall(r"(?<![\d.])[1-9]\d*\.\d+(?![\d.]|\s*[%°])", brackets)
    for clause in sorted(set(clauses)):
        start = "" if "." in clause else "(?m)^"  # пункт из одной цифры ищем только в начале строки
        if not re.search(rf"{start}(?<![\d.]){re.escape(clause)}(?!\d)", material):
            errors.append(f"в документах нет пункта {clause}, убери ссылку на него")
    for value, unit in sorted(set(re.findall(r"(\d+)\s*(минут|км/ч|метр)", text))):
        if not re.search(rf"(?<!\d){value}(?!\d)", material):
            errors.append(f"значения «{value} {unit}» нет в исходных данных, убери его")
    volume = (ml or {}).get("интенсивность, авт./ч")
    if volume is not None and str(volume) not in text:
        errors.append(f"не назван прогноз модели на запрошенный час: {volume} авт./ч")
    return errors


def call_result(call, result):
    """Сообщения с результатом инструмента. Если функцию вызвала LLM (function calling), это пара
    «function_call + сообщение с ролью function», иначе - обычное сообщение с результатом."""
    text = json.dumps(result, ensure_ascii=False, default=str)
    if call:
        return [call, ToolMessage(text, tool_call_id=call.tool_calls[0]["id"])]
    return [HumanMessage(f"Результат модели:\n{text}")]


def compact(result):
    """Результат модели без длинных массивов - для промпта и журнала."""
    skip = ("профиль", "timeline", "типовой профиль кластера", "ключевой кадр")
    return {k: v for k, v in result.items() if k not in skip}


def short(ml):
    """Одна строка о результате модели - для контекстного окна ситуации."""
    if "интенсивность, авт./ч" in ml:
        return f"Прогноз на {ml['дата']} {ml['час']}:00 - {ml['интенсивность, авт./ч']} авт./ч ({ml['уровень загрузки']})"
    if "события" in ml:
        ev = ", ".join(f"{e['событие']} с {e['начало, с']} с" for e in ml["события"]) or "событий нет"
        return f"Видео {ml['длительность, с']} с: {ev}"
    if "класс" in ml:
        return f"{ml['модель'].split(' (')[0]}: {ml['класс']} ({ml['уверенность']:.0%})"
    if "кластер" in ml:
        return f"Тип дня: {ml['кластер']}{', нетипичный' if ml['нетипичный день'] else ''}"
    if "рекомендации" in ml:
        routes = ", ".join(str(r["маршрут"]) for r in ml["рекомендации"])
        return f"Рекомендованы маршруты: {routes}"
    return ml.get("модель", "")


def rule_intent(question):
    """Правила выбора агента по ключевым словам. None - явных признаков нет."""
    t = question.lower()
    if re.search(r"привет|что ты умеешь|кто ты", t):
        return "chat"
    if re.search(r"погод|температур|справочник|какие\s+(автобус|трамва|троллейбус|маршрут)\w*\s+(идут|ходят)", t):
        return "data"
    if re.search(r"этой ситуации|этом случае|регламент|пдд|правил\w* дорожного|"
                 r"что должен|как действовать|через сколько|сколько минут|расстояни", t):
        return "rag"
    if re.search(r"прогноз|загрузк|интенсивн|пассажир\w*\s*№?\s*\d|перекрыт|подбери маршрут|водител|контрол[её]р|"
                 r"оператор|сообщени|столкн|не горит|сломал|заглох|авари", t):
        return "ml"
    if "что делать" in t:
        return "rag"
    return None


class RagAgent:
    """Агент-навигатор по базе знаний: решает, где искать, ищет фрагменты и отвечает по ним."""
    name = "Агент-навигатор по базе знаний"

    def __init__(self, a):
        self.a = a

    def search(self, query, k=3, only=None):
        """Навигация: если документ известен (из результата модели или из слова «ПДД»), ищем только в нём."""
        if re.search(r"пдд|правил\w* дорожного", query.lower()):
            only = "10_pdd"
        return self.a.kb.search(query, k, only)

    def answer(self, state):
        q, only = state["question"], None
        if re.search(r"этой ситуации|этом случае|что делать\??$|как быть", q.lower()) and state.get("situation"):
            last = state["situation"].splitlines()[-1]  # уточняем запрос последним результатом модели
            q = re.sub(r"\bа\b|что( мне)? делать|в (этой ситуации|этом случае)|как быть|\?", "", q, flags=re.I)
            only, text = next((reg for key, reg in REGULATIONS.items() if key in last), (None, last))
            q = f"{text} {q.strip()}".strip()
            state["trace"].append({"шаг": "уточнение запроса по окну ситуации", "запрос": q})
        docs = self.search(q, only=only)
        if state.get("attachment", {}).get("type") == "doc":
            name = state["attachment"]["name"]
            docs = self.a.kb.search(q, 3, only=name) + docs[:2]
        context = format_docs(docs)
        answer = self.a.run_chain("RAG-цепочка", chains.RAG, {"context": context, "question": state["question"],
                                                              "history": state["history"]}, state["trace"])
        material = "\n".join([state["question"], *(m.content for m in state["history"]), context])
        return {"sources": docs, "answer": self.a.self_check(answer, material, state["trace"])}

    def regulation_for(self, ml):
        """Регламент под результат модели. Для сообщений в запрос добавляется сам текст: класс «неисправность
        инфраструктуры» один, а регламент для светофора и для контактной сети разный."""
        if "пассажир" in ml:  # подбор маршрутов одному пассажиру, регламент для этого не нужен
            return "не нужен", []
        key = ml.get("класс") or ml.get("уровень загрузки")
        if "события" in ml:
            key = ml["события"][0]["событие"] if ml["события"] else max(ml["доля кадров по классам"], key=ml["доля кадров по классам"].get)
        if "рекомендации" in ml:
            key = "рекомендации"
        if "кластер" in ml:
            key = "кластер"
        only, query = REGULATIONS.get(key, (None, key))
        query = f"{query} {ml.get('текст', '')}".strip()
        docs = self.search(query, only=only)
        if "предупреждение" in ml:  # модель не уверена: добавляем регламент по второму вероятному классу
            second = next(c for c in ml.get("вероятности") or ml["другие варианты"] if c != key)
            only, extra = REGULATIONS[second]
            query, docs = f"{query}; {extra}", docs[:2] + self.search(f"{extra} {ml.get('текст', '')}", 2, only)
        return query, docs


class MLAgent:
    """Агент ML-моделей: выбирает модель, готовит для неё данные, запускает и просит LLM объяснить результат.
    Если данных для модели не хватает, задаёт диспетчеру уточняющий вопрос."""
    name = "Агент ML-моделей"
    ASK = {"forecast_traffic": "На какой день и час нужен прогноз?",
           "recommend_routes": "Назовите номер перекрытого маршрута или номер пассажира."}

    def __init__(self, a):
        self.a = a

    def choose_tool(self, state):
        """Возвращает инструмент, аргументы и сообщение LLM с вызовом функции (если оно было)."""
        att = state.get("attachment") or {}
        if att.get("type") == "image":
            return "classify_image", {"path": att["path"]}, None
        if att.get("type") == "video":
            return "analyze_video", {"path": att["path"]}, None
        tool, args, call = self.a.select_tool(tools.ML_TOOLS, self.tool_rule(state["question"]), state)
        if call and not call.tool_calls:  # LLM не вызвала функцию, а задала вопрос
            return tool, None, call
        tool = tool or "classify_message"
        return tool, args or self.args_from_text(tool, state["question"]), call

    @staticmethod
    def tool_rule(question):
        t = question.lower()
        # сначала явные признаки происшествия: «столкнулись, перекрыта полоса» - это сообщение, а не перекрытие маршрута
        if re.search(r"столкн|не горит|сломал|заглох|авари|двер|дтп|пожар|загорел", t):
            return "classify_message"
        if re.search(r"пассажир\w*\s*№?\s*\d|альтернатив|перекрыт|рекоменд|подбери маршрут", t):
            return "recommend_routes"
        if re.search(r"прогноз|загрузк|интенсивн", t):
            return "forecast_traffic"
        if re.search(r"водител|контрол[её]р|оператор|сообщени", t):
            return "classify_message"
        return None

    @staticmethod
    def args_from_text(tool, question):
        """Аргументы инструмента из текста запроса - для локальной модели."""
        q = question.lower()
        if tool == "forecast_traffic":
            when = parse_when(question)
            return {"date": f"{when:%Y-%m-%d}", "hour": when.hour, "weather": q, "holiday": "праздник" in q}
        if tool == "recommend_routes":
            pas = re.search(r"пассажир\w*\s*(?:№|id|номер)?\s*(\d+)", q)
            route = re.search(r"маршрут\w*\s*(?:№\s*)?(\d+)", q)
            return {"passenger_id": int(pas[1]) if pas else None, "route": int(route[1]) if route else None}
        return {"text": re.sub(r"^(классифицируй|определи тип)[^:]*:\s*", "", question, flags=re.I)}

    def question_back(self, tool, args, call, question):
        """Обратное взаимодействие: текст уточняющего вопроса или None, если данных хватает."""
        if call and not call.tool_calls:
            return call.content
        if tool == "forecast_traffic" and not has_when(question):
            return self.ASK[tool]
        if tool == "recommend_routes" and not (args.get("passenger_id") or args.get("route")):
            return self.ASK[tool]
        return None

    def run_tool(self, tool, args, trace):
        if tool == "forecast_traffic":
            when = datetime.fromisoformat(args["date"]).replace(hour=int(args["hour"]))
            weather = weather_from_text(args.get("weather") or "")
            if weather is None:  # погоду ML-агент запрашивает у агента внешних данных
                try:
                    weather = self.a.data_agent.weather(DEFAULT_CITY, when)
                    trace.append({"шаг": "ML-агент запросил погоду у агента внешних данных",
                                  "погода": f"{weather['weather']}, {weather['temp_c']} °C"})
                except Exception as e:
                    weather = {"weather": "облачно", "temp_c": 5.0, "rain_1h": 0.0, "clouds_all": 70,
                               "источник": f"по умолчанию (Open-Meteo недоступен: {e.__class__.__name__})"}
            holiday = bool(args.get("holiday")) or (when.month, when.day) in HOLIDAYS
            return ml_tools.forecast_traffic(when, weather, holiday=holiday)
        if tool == "classify_message":
            return ml_tools.classify_message(args["text"])
        if tool == "recommend_routes":
            if args.get("passenger_id"):
                return ml_tools.recommend_for_passenger(args["passenger_id"],
                                                        exclude=[args["route"]] if args.get("route") else [])
            return ml_tools.alternatives_for_route(args["route"])
        if tool == "classify_image":
            return ml_tools.classify_image(args["path"])
        if tool == "analyze_video":
            return ml_tools.analyze_video(args["path"])
        if tool == "cluster_day":
            return ml_tools.cluster_day(args["profile"])
        raise ValueError(f"нет инструмента {tool}")

    def run(self, state):
        tool, args, call = self.choose_tool(state)
        question = self.question_back(tool, args, call, state["question"])
        if question:
            state["trace"].append({"шаг": "не хватает данных, агент задал уточняющий вопрос"})
            return {"tool": tool, "answer": question, "asked": tool}
        t0 = time.time()
        try:
            ml = self.run_tool(tool, args, state["trace"])
        except Exception as e:
            return {"tool": tool, "answer": f"Не удалось выполнить инструмент {tool}: {e}"}
        state["trace"].append({"шаг": f"инструмент {tool}", "время, с": round(time.time() - t0, 1),
                               "результат": short(ml)})
        return {"tool": tool, "ml": ml, "explanation": self.explain(state["question"], ml, state["trace"], call)}

    def explain(self, question, ml, trace, call=None):
        return self.a.run_chain("цепочка интерпретации ML", chains.ML_EXPLAIN,
                                {"question": question, "call": call_result(call, compact(ml))}, trace,
                                functions=tools.ML_TOOLS if call else None)


class DataAgent:
    """Агент внешних данных: погода из интернета, справочник маршрутов, загруженные таблицы."""
    name = "Агент внешних данных"

    def __init__(self, a):
        self.a = a

    def weather(self, city, when):
        return external.get_weather(city, when)

    @staticmethod
    def tool_rule(question):
        t = question.lower()
        if re.search(r"погод|температур|осадк|снег|дожд", t):
            return "get_weather"
        return "find_routes" if re.search(r"маршрут|автобус|трамва|троллейбус|район", t) else None

    @staticmethod
    def args_from_text(tool, question):
        if tool == "find_routes":
            return external.routes_args(question)
        when = parse_when(question)
        m = re.search(r"\bв\s+([А-ЯЁ][а-яё-]+)", question)
        city = m[1] if m and m[1] != "Москве" else DEFAULT_CITY
        if city.endswith("и"):
            city = city[:-1] + "ь"  # грубо: «в Казани» -> «Казань»
        return {"city": city, "date": f"{when:%Y-%m-%d}", "hour": when.hour}

    def run_tool(self, tool, args):
        if tool == "find_routes":
            table = external.find_routes(args.get("district"), args.get("kind"), args.get("route"))
            return {"найдено маршрутов": len(table), "маршруты": table.to_dict("records")}
        now = datetime.now()
        when = datetime.fromisoformat(args.get("date") or f"{now:%Y-%m-%d}")
        hour = args.get("hour")
        when = when.replace(hour=int(hour) if hour is not None else now.hour)
        try:
            return self.weather(args.get("city") or DEFAULT_CITY, when)
        except ValueError:  # город не найден
            return self.weather(DEFAULT_CITY, when)

    def run(self, state):
        att = state.get("attachment") or {}
        if att.get("type") == "table":
            df = external.read_table(att["path"])
            data = {"таблица": att["name"], **external.table_summary(df)}
            profile = external.day_profile(df)
            state["trace"].append({"шаг": "инструмент analyze_table", "строк": len(df)})
            if profile:  # почасовые замеры за сутки -> передаём ML-агенту для кластеризации
                data["профиль"] = profile
                ml = self.a.ml_agent.run_tool("cluster_day", {"profile": profile}, state["trace"])
                state["trace"].append({"шаг": "агент данных передал профиль ML-агенту (cluster_day)",
                                       "результат": short(ml)})
                return {"tool": "analyze_table", "data": data, "ml": ml,
                        "explanation": self.a.ml_agent.explain(state["question"], ml, state["trace"])}
            return {"tool": "analyze_table", "data": data}
        tool, args, call = self.a.select_tool(tools.DATA_TOOLS, self.tool_rule(state["question"]), state)
        tool = tool or "find_routes"
        data = self.run_tool(tool, args or self.args_from_text(tool, state["question"]))
        state["trace"].append({"шаг": f"инструмент {tool}"})
        return {"tool": tool, "data": data, "call": call_result(call, data) if call else []}


def format_docs(docs):
    return "\n\n".join(d["text"].lstrip("# ") for d in docs)  # каждый фрагмент начинается с названия документа


class Assistant:
    def __init__(self, kb):
        self.kb = kb
        self.rag_agent, self.ml_agent, self.data_agent = RagAgent(self), MLAgent(self), DataAgent(self)
        self.dialog = Window(DIALOG_WINDOW)        # контекстное окно 1: диалог
        self.situation = Window(SITUATION_WINDOW)  # контекстное окно 2: последние результаты моделей
        self.pending = None  # запрос, по которому агент задал уточняющий вопрос: (текст, инструмент)
        self.llm_kind = "local"
        self.graph = self.build_graph()

    # ---------- вызов цепочки с переключением на локальную модель при сбое GigaChat ----------
    def run_chain(self, name, prompt, inputs, trace, short=False, functions=None, choose=False):
        """prompt | llm | parser. short=True - служебная цепочка, ответ из пары слов (max_tokens=10).
        functions - описания функций для GigaChat; choose=True - модель должна вызвать одну из них, тогда
        возвращается сообщение целиком, а не текст."""
        t0 = time.time()
        api_log.STEP["name"] = name

        def call(kind):
            llm, data = get_llm(kind), inputs
            if kind == "gigachat" and functions:
                llm = llm.bind_tools(functions, tool_choice="auto" if choose else "none")
            elif short:
                llm = llm.bind(max_tokens=10)
            if kind == "local" and inputs.get("call"):  # GigaChat отключился посередине: результат - текстом
                data = {**inputs, "call": [HumanMessage(inputs["call"][-1].content)]}
            return (prompt | llm).invoke(data) if choose else (prompt | llm | chains.PARSER).invoke(data).strip()
        try:
            out = call(self.llm_kind)
        except Exception as e:
            if self.llm_kind != "gigachat":
                raise
            trace.append({"шаг": "GigaChat не ответил, переключаюсь на локальную модель", "ошибка": str(e)[:200]})
            self.llm_kind = "local"
            if choose:  # у локальной модели свой способ выбора инструмента
                return None
            out = call("local")
        trace.append({"шаг": name, "LLM": NAMES[self.llm_kind], "время, с": round(time.time() - t0, 1)})
        return out

    def select_tool(self, functions, rule, state):
        """Выбор инструмента агентом: (название, аргументы, сообщение LLM с function_call).
        GigaChat вызывает функцию сама. Локальная модель отвечает на процессоре несколько секунд, поэтому для неё
        сначала правило по ключевым словам, а LLM - только если правило не сработало."""
        question, trace = state["question"], state["trace"]
        if self.llm_kind == "gigachat":
            now = datetime.now()  # календарь на неделю: сама модель ошибалась в дате «в пятницу»
            days = [now + timedelta(days=i) for i in range(1, 8)]
            calendar = "; ".join(f"{WEEKDAY_NAMES[d.weekday()]} = {d:%Y-%m-%d}" for d in days)
            msg = self.run_chain("выбор инструмента (function calling)", chains.TOOL_CALL,
                                 {"question": question, "calendar": calendar,
                                  "now": f"{WEEKDAY_NAMES[now.weekday()]} {now:%Y-%m-%d %H:%M}"},
                                 trace, functions=functions, choose=True)
            if msg is not None and msg.tool_calls:
                c = msg.tool_calls[0]
                trace.append({"шаг": "LLM вернула function_call", "инструмент": c["name"],
                              "аргументы": json.dumps(c["args"], ensure_ascii=False)})
                day = f"{parse_when(question):%Y-%m-%d}"
                if "date" in c["args"] and names_day(question) and c["args"]["date"] != day:
                    c["args"]["date"] = day  # дату из слов «завтра», «в пятницу» перепроверяем кодом
                    trace.append({"шаг": "дата исправлена по календарю", "дата": day})
                return c["name"], c["args"], msg
            if msg is not None and "?" in msg.content and rule in MLAgent.ASK:
                return rule, None, msg
        if rule:
            trace.append({"шаг": "инструмент выбран по правилам", "инструмент": rule})
            return rule, None, None
        out = self.run_chain("цепочка выбора инструмента", chains.TOOL_CHOICE,
                             {"tools": tools.as_text(functions), "question": question}, trace, short=True)
        return pick(out, tools.names(functions)), None, None

    def self_check(self, answer, material, trace, ml=None):
        """Self-refine: код ищет ошибки в ответе, LLM один раз исправляет их."""
        errors = find_errors(answer, material, ml)
        if not errors:
            trace.append({"шаг": "самопроверка ответа", "результат": "ошибок нет"})
            return answer
        trace.append({"шаг": "самопроверка ответа", "результат": "; ".join(errors)})
        fixed = self.run_chain("цепочка исправления ответа", chains.FIX,
                               {"material": material, "answer": answer, "errors": "\n".join(errors)}, trace)
        left = find_errors(fixed, material, ml)
        trace.append({"шаг": "повторная проверка", "результат": "; ".join(left) or "ошибок нет"})
        return fixed if len(left) < len(errors) else answer

    def windows(self):
        # длинные ответы укорачиваем, чтобы влезть в контекст локальной модели (4096 токенов)
        dialog = [m.model_copy(update={"content": m.content[:600]}) for m in self.dialog.last(start_on="human")]
        return dialog, "\n".join(m.content for m in self.situation.last()) or "нет"

    # ---------- узлы графа ----------
    def node_router(self, state):
        att = (state.get("attachment") or {}).get("type")
        forced = {"ML-модели": "ml", "База знаний (RAG)": "rag", "Внешние данные": "data"}.get(state.get("mode"))
        if att in ("image", "video"):
            intent, how = "ml", "по вложению"
        elif att == "table":
            intent, how = "data", "по вложению"
        elif att == "doc":
            intent, how = "rag", "по вложению"
        elif forced:
            intent, how = forced, "режим выбран в интерфейсе"
        elif self.llm_kind == "local" and rule_intent(state["question"]):
            # вызов локальной модели занимает несколько секунд, поэтому явные случаи решают правила,
            # а LLM получает только неоднозначные запросы
            intent, how = rule_intent(state["question"]), "правила (локальная модель)"
        else:
            prev = next((m.content for m in reversed(state["history"]) if m.type == "human"), "нет")
            out = self.run_chain("цепочка маршрутизации", chains.ROUTER,
                                 {"question": state["question"], "previous": prev[:200],
                                  "examples": chains.ROUTER_EXAMPLES}, state["trace"], short=True)
            intent = pick(out, ["ml", "rag", "data", "chat"])
            how = "LLM"
            if intent is None:  # запасное правило по ключевым словам
                state["trace"].append({"шаг": "ответ LLM не по формату", "ответ": out[:80]})
                intent, how = rule_intent(state["question"]) or "rag", "ключевые слова"
        agent = {"ml": MLAgent.name, "rag": RagAgent.name, "data": DataAgent.name, "chat": "диалог"}[intent]
        state["trace"].append({"шаг": "маршрутизация", "намерение": intent, "агент": agent, "как": how})
        return {"intent": intent, "agent": agent}

    def node_ml(self, state):
        return self.ml_agent.run(state)

    def node_data(self, state):
        return self.data_agent.run(state)

    def node_rag(self, state):
        if state.get("ml"):  # вызван после ML-агента: ищем регламент под результат модели
            query, docs = self.rag_agent.regulation_for(state["ml"])
            state["trace"].append({"шаг": "агент RAG подобрал регламент под результат модели", "запрос": query})
            return {"sources": docs}
        return self.rag_agent.answer(state)

    def node_chat(self, state):
        return {"answer": self.run_chain("диалоговая цепочка", chains.CHAT,
                                         {"question": state["question"], "history": state["history"]},
                                         state["trace"])}

    def node_final(self, state):
        data = state.get("data") or {}
        data = {k: v for k, v in data.items() if k != "профиль"}
        call = state.get("call") or []  # данные, полученные через function calling, идут ответом функции
        ml = state.get("ml") or {}
        injured_unknown = state.get("tool") == "classify_message" and ml["класс"] == "ДТП" \
            and not re.search(r"пострада|травм|ранен|погиб", state["question"].lower())
        # новое происшествие не связано с прошлым разговором, старые сообщения только мешают
        history = [] if state.get("tool") in ("classify_message", "classify_image", "analyze_video") else state["history"]
        docs = state.get("sources", [])
        context = format_docs(docs)
        data = json.dumps(data, ensure_ascii=False, default=str)[:1500] if data and not call else ""
        facts = [("Объяснение результата модели", state.get("explanation")), ("Внешние данные", data),
                 ("Фрагменты регламентов", context)]  # пустые части в промпт не попадают
        steps = chains.STEPS if docs else chains.NO_STEPS
        if any(d["source"].startswith("08_") for d in docs):
            steps += chains.TABLE_STEP
        answer = self.run_chain("цепочка итогового ответа", chains.FINAL, {
            "steps": steps, "check": chains.CHECK_INJURED if injured_unknown else "", "question": state["question"],
            "facts": "\n\n".join(f"{name}:\n{text}" for name, text in facts if text),
            "situation": state["situation"], "history": history, "call": call},
            state["trace"], functions=tools.DATA_TOOLS if call else None)
        material = "\n".join([state["question"], *(m.content for m in [*history, *call]),
                              json.dumps(compact(ml), ensure_ascii=False, default=str), data, context])
        return {"answer": self.self_check(answer, material, state["trace"], ml)}

    def build_graph(self):
        g = StateGraph(State)
        for name, fn in [("router", self.node_router), ("ml_agent", self.node_ml), ("rag_agent", self.node_rag),
                         ("data_agent", self.node_data), ("chat", self.node_chat), ("final", self.node_final)]:
            g.add_node(name, fn)
        g.add_edge(START, "router")
        g.add_conditional_edges("router", lambda s: {"ml": "ml_agent", "rag": "rag_agent", "data": "data_agent",
                                                     "chat": "chat"}[s["intent"]])
        g.add_conditional_edges("ml_agent", lambda s: END if s.get("answer") else "rag_agent")
        g.add_conditional_edges("data_agent", lambda s: "rag_agent" if s.get("ml") else "final")
        g.add_conditional_edges("rag_agent", lambda s: "final" if s.get("ml") else END)
        g.add_edge("chat", END)
        g.add_edge("final", END)
        return g.compile()

    # ---------- основной метод ----------
    def ask(self, question, attachment=None, mode="Авто", llm_mode="Авто"):
        self.llm_kind = choose(llm_mode)
        t0 = time.time()
        history, situation = self.windows()
        state = {"question": question, "attachment": attachment or {}, "mode": mode, "history": history,
                 "situation": situation, "trace": []}
        if self.pending and not attachment and rule_intent(question) in (None, "ml") \
                and MLAgent.tool_rule(question) in (None, self.pending[1]):  # это ответ на уточняющий вопрос
            state["question"] = f"{self.pending[0]} {question}"
            state["trace"].append({"шаг": "запрос дополнен ответом на уточняющий вопрос", "запрос": state["question"]})
        self.pending = None
        try:
            result = self.graph.invoke(state)
            ok, error = True, None
        except Exception as e:
            result = {**state, "answer": f"Ошибка при обработке запроса: {e}", "intent": state.get("intent")}
            ok, error = False, f"{e.__class__.__name__}: {e}"
        if result.get("asked"):
            self.pending = (state["question"], result["asked"])
        result["llm"] = NAMES[self.llm_kind]
        result["seconds"] = round(time.time() - t0, 1)
        self.dialog.add(HumanMessage(question))
        self.dialog.add(AIMessage(result["answer"]))
        if result.get("ml"):
            self.situation.add(AIMessage(short(result["ml"])))
        log_request({"question": question, "attachment": (attachment or {}).get("type"), "mode": mode,
                     "llm": result["llm"], "intent": result.get("intent"), "tool": result.get("tool"),
                     "ml": short(result["ml"]) if result.get("ml") else None,
                     "sources": [s["source"] for s in result.get("sources", [])], "seconds": result["seconds"],
                     "ok": ok, "error": error, "answer_len": len(result["answer"]),
                     "steps": [t.get("шаг") for t in result.get("trace", [])]})
        return result

    def clear(self):
        self.dialog.clear()
        self.situation.clear()
        self.pending = None
