"""Описания инструментов агентов (JSON Schema).

GigaChat получает их в поле functions запроса и возвращает function_call: имя функции и аргументы. Функцию
выполняет наш код, результат уходит обратно в модель сообщением с ролью function.
"""

DISTRICTS = ["Центральный", "Северный", "Южный", "Западный", "Восточный", "Заречный", "Промышленный", "Академический"]
KINDS = ["автобус", "троллейбус", "трамвай", "электробус"]


def function(name, description, required=(), **properties):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(required)}}}


DATE = {"type": "string", "description": "дата в формате ГГГГ-ММ-ДД"}
HOUR = {"type": "integer", "description": "час от 0 до 23"}

ML_TOOLS = [
    function("forecast_traffic", "Прогноз загрузки магистрали (авт./ч) на дату и час", ["date", "hour"],
             date=DATE, hour=HOUR,
             weather={"type": "string", "enum": ["ясно", "облачно", "дождь", "снег", "туман"],
                      "description": "погода; заполнять, только если она названа в запросе"},
             holiday={"type": "boolean", "description": "true, если в запросе сказано, что это праздник"}),
    function("classify_message", "Определить тип происшествия по сообщению водителя, пассажира или контролёра",
             ["text"], text={"type": "string", "description": "полный текст запроса без сокращений, вместе с отправителем"}),
    function("recommend_routes", "Подобрать маршруты пассажиру или замену перекрытому маршруту",
             passenger_id={"type": "integer", "description": "номер пассажира; только если он назван в запросе"},
             route={"type": "integer", "description": "номер перекрытого маршрута; только если он назван"}),
]
DATA_TOOLS = [
    function("get_weather", "Погода в городе на ближайшие 7 дней: температура, осадки, облачность",
             city={"type": "string", "description": "город в именительном падеже; если не назван, не заполнять"},
             date=DATE, hour=HOUR),
    function("find_routes", "Поиск маршрутов в справочнике по району, виду транспорта или номеру",
             district={"type": "string", "enum": DISTRICTS, "description": "район города"},
             kind={"type": "string", "enum": KINDS, "description": "вид транспорта"},
             route={"type": "integer", "description": "номер маршрута"}),
]


def names(tools):
    return [t["function"]["name"] for t in tools]


def as_text(tools):
    """Список инструментов обычным текстом - для локальной модели."""
    return "\n".join(f"{t['function']['name']} - {t['function']['description']}" for t in tools)
