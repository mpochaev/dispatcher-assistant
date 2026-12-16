"""Внешние данные: погода из интернета (Open-Meteo), таблицы (CSV/XLSX), справочник маршрутов."""
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from assistant import api_log
from assistant.config import DATA, DEFAULT_CITY
from assistant.tools import DISTRICTS, KINDS

ROUTES = pd.read_csv(DATA / "routes.csv")
HTTP = requests.Session()
HTTP.hooks["response"].append(api_log.requests_hook)  # все запросы погоды попадают в API-трейс


def weather_group(code):
    """Код погоды WMO (Open-Meteo) -> группа погоды, на которой обучена модель А."""
    if code in (0, 1):
        return "ясно"
    if code in (2, 3):
        return "облачно"
    if code in (45, 48):
        return "туман"
    if 71 <= code <= 77 or code in (85, 86):
        return "снег"
    return "дождь"


def get_weather(city=DEFAULT_CITY, when=None):
    """Прогноз погоды на заданный час (до 7 дней вперёд). Источник: api.open-meteo.com, ключ не нужен."""
    when = when or datetime.now()
    geo = HTTP.get("https://geocoding-api.open-meteo.com/v1/search",
                   params={"name": city, "count": 1, "language": "ru"}, timeout=15).json()
    if not geo.get("results"):
        raise ValueError(f"Город не найден: {city}")
    place = geo["results"][0]
    data = HTTP.get("https://api.open-meteo.com/v1/forecast", timeout=15, params={
        "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto", "forecast_days": 7,
        "hourly": "temperature_2m,precipitation,rain,snowfall,cloud_cover,weather_code"}).json()["hourly"]
    times = pd.to_datetime(data["time"])
    i = int(abs(times - pd.Timestamp(when).floor("h")).argmin())
    return {"город": place["name"], "время": times[i].strftime("%d.%m.%Y %H:%M"),
            "temp_c": data["temperature_2m"][i], "rain_1h": data["rain"][i] or 0.0,
            "snow_cm": data["snowfall"][i] or 0.0, "clouds_all": data["cloud_cover"][i],
            "weather": weather_group(data["weather_code"][i]), "источник": "api.open-meteo.com"}


def read_table(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path, sep=None, engine="python")


def table_summary(df):
    num = df.select_dtypes("number")
    return {"строк": len(df), "столбцов": df.shape[1], "столбцы": list(map(str, df.columns)),
            "пропусков": int(df.isna().sum().sum()),
            "статистика": num.describe().round(1).to_dict() if not num.empty else {}}


def day_profile(df):
    """Если таблица - почасовые замеры за сутки (24 строки), возвращает 24 значения интенсивности."""
    num = df.select_dtypes("number")
    if len(df) == 24 and num.shape[1] >= 1:
        value_col = [c for c in num.columns if "час" not in str(c).lower() and "hour" not in str(c).lower()]
        col = value_col[-1] if value_col else num.columns[-1]
        return [float(v) for v in num[col].values]
    return None


def routes_args(text):
    """Район, вид транспорта и номер маршрута из текста запроса (когда аргументы не вернула сама LLM)."""
    t = text.lower()
    num = re.search(r"(?:маршрут\w*|№)\s*(\d{1,2})", t)
    return {"district": next((d for d in DISTRICTS if d.lower()[:5] in t), None),
            "kind": next((k for k in KINDS if k[:6] in t), None), "route": int(num[1]) if num else None}


def find_routes(district=None, kind=None, route=None):
    """Поиск по справочнику маршрутов: по району, виду транспорта и номеру."""
    res = ROUTES
    if district:
        res = res[res["via"].str.contains(district)]
    if kind:
        res = res[res["type"] == kind]
    if route:
        res = res[res["route"] == route]
    return res.sort_values("interval_min").head(10)
