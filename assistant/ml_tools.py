"""ML-инструменты ассистента: обёртки над обученными моделями А-Д и анализ видео.

Модели загружаются один раз при первом обращении. Каждая функция возвращает словарь с результатом,
который потом объясняет LLM.
"""
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from time import time

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image

from assistant import api_log
from assistant.config import DATA, MODELS, UPLOADS
from ml.model_a_traffic import load_level, traffic_features
from ml.model_v_image import ARCHS, load_image, to_tensor

CONFIDENT = 0.6  # ниже этой вероятности класс на фото и видео считаем ненадёжным
CONFIDENT_TEXT = 0.5  # то же для сообщений: классов шесть, поэтому вероятность верного ответа обычно ниже
ROUTES = pd.read_csv(DATA / "routes.csv").set_index("route")
WEEKDAY_NAMES = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]


@lru_cache
def model(name):
    if name == "v":
        ck = torch.load(MODELS / "model_v_image.pt", weights_only=False)
        net = ARCHS[ck["arch"]](pretrained=False) if "MobileNet" in ck["arch"] else ARCHS[ck["arch"]]()
        net.load_state_dict(ck["state_dict"])
        net.eval()
        ck["net"] = net
        return ck
    return joblib.load(MODELS / f"model_{name}.joblib")


# ---------- Модель А: прогноз загрузки ----------
def forecast_traffic(when: datetime, weather: dict, holiday=False):
    m = model("a_traffic")
    day = pd.DataFrame({"date_time": pd.date_range(pd.Timestamp(when).normalize(), periods=24, freq="h")})
    day["is_holiday"] = holiday
    day["temp_c"] = weather.get("temp_c", 10.0)
    day["rain_1h"] = weather.get("rain_1h", 0.0)
    day["clouds_all"] = weather.get("clouds_all", 50)
    day["weather"] = weather.get("weather", "облачно")
    t0 = time()
    X = traffic_features(day)
    y = m["model"].predict(X)
    api_log.add_model("Модель А", f"{m['name']}.predict", t0, {"признаки (24 часа)": X.to_dict("records")},
                      {"predict": y.tolist()})
    profile = np.clip(y, 0, None).round().astype(int)
    vol = int(profile[when.hour])
    return {"модель": f"А - прогноз загрузки ({m['name']})", "дата": when.strftime("%d.%m.%Y"),
            "день недели": WEEKDAY_NAMES[when.weekday()], "час": when.hour, "интенсивность, авт./ч": vol,
            "уровень загрузки": load_level(vol),
            "пиковый час дня": int(profile.argmax()), "максимум за день": int(profile.max()),
            "праздничный день": bool(holiday), "погода в расчёте": {k: weather[k] for k in ("weather", "temp_c", "rain_1h") if k in weather},
            "средняя ошибка модели (MAE), авт./ч": round(m["test_metrics"]["MAE"]),
            "профиль": profile.tolist()}


# ---------- Модель Б: классификация сообщения ----------
def classify_message(text):
    m = model("b_text")
    t0 = time()
    proba = m["model"].predict_proba([text])[0]
    api_log.add_model("Модель Б", f"{m['name']}.predict_proba", t0, {"text": [text]},
                      {"classes": list(m["model"].classes_), "predict_proba": proba.tolist()})
    order = np.argsort(-proba)
    classes = m["model"].classes_
    result = {"модель": f"Б - классификация сообщения ({m['name']})", "текст": text,
              "класс": classes[order[0]], "уверенность": round(float(proba[order[0]]), 3),
              "другие варианты": {classes[i]: round(float(proba[i]), 3) for i in order[1:3]}}
    if proba[order[0]] < CONFIDENT_TEXT:
        result["предупреждение"] = "модель не уверена в типе происшествия, диспетчер должен проверить его сам"
    return result


# ---------- Модель В: изображение и видео ----------
def _predict_images(images):
    ck = model("v")
    x = to_tensor(np.stack([load_image(im) for im in images]))
    t0 = time()
    with torch.no_grad():
        logits = ck["net"](x)
        p = torch.softmax(logits, 1).numpy()
    # тензор целиком - это сотни тысяч чисел, поэтому пишем его форму, статистику и начало первой строки пикселей
    api_log.add_model("Модель В", f"{ck['arch']}.forward", t0,
                      {"images": [str(im) if isinstance(im, (str, Path)) else f"кадр {i}" for i, im in enumerate(images)],
                       "tensor": {"shape": list(x.shape), "dtype": str(x.dtype), "min": x.min().item(),
                                  "max": x.max().item(), "mean": x.mean().item(), "начало": x[0, 0, 0, :10].tolist()}},
                      {"classes": ck["classes"], "logits": logits.tolist(), "softmax": p.tolist()})
    return p


def classify_image(path_or_img):
    ck = model("v")
    p = _predict_images([path_or_img])[0]
    order = np.argsort(-p)
    ru = [ck["classes_ru"][c] for c in ck["classes"]]
    result = {"модель": f"В - классификация дорожной ситуации ({ck['arch']})", "класс": ru[order[0]],
              "уверенность": round(float(p[order[0]]), 3),
              "вероятности": {ru[i]: round(float(p[i]), 3) for i in order}}
    if p[order[0]] < CONFIDENT:
        result["предупреждение"] = "модель не уверена, диспетчер должен сам посмотреть на кадр"
    return result


def analyze_video(path, step_sec=0.5, alert=CONFIDENT):
    """Каждые step_sec секунд берём кадр, классифицируем моделью В, считаем «движение» по разности кадров.
    Событие (ДТП/возгорание) фиксируется, если класс держится на 2 кадрах подряд с вероятностью > alert."""
    ck = model("v")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(fps * step_sec)))
    frames, times, motion, prev, i = [], [], [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(float)
            motion.append(0.0 if prev is None else float(np.abs(gray - prev).mean()))
            prev = gray
            frames.append(Image.fromarray(rgb))
            times.append(i / fps)
        i += 1
    cap.release()
    if not frames:
        raise ValueError("Не удалось прочитать кадры видео")
    P = np.concatenate([_predict_images(frames[k:k + 64]) for k in range(0, len(frames), 64)])
    ru = [ck["classes_ru"][c] for c in ck["classes"]]
    labels = [ru[j] for j in P.argmax(1)]
    timeline = pd.DataFrame({"t, с": np.round(times, 1), "класс": labels,
                             "вероятность": P.max(1).round(3), "движение": np.round(motion, 1)})
    events = []
    for cls in ("accident", "fire"):
        j = ck["classes"].index(cls)
        hot = P[:, j] > alert
        for k in range(1, len(hot)):
            if hot[k] and hot[k - 1] and not (k > 1 and hot[k - 2]):
                events.append({"событие": ck["classes_ru"][cls], "начало, с": round(times[k - 1], 1),
                               "уверенность модели": round(float(P[k - 1:k + 1, j].min()), 2)})
    worst = int(P[:, [ck["classes"].index("accident"), ck["classes"].index("fire")]].max(1).argmax())
    key_path = UPLOADS / "keyframe.jpg"
    frames[worst].save(key_path)
    shares = timeline["класс"].value_counts(normalize=True).round(3).to_dict()
    return {"модель": f"В - анализ видео покадрово ({ck['arch']})", "длительность, с": round(i / fps, 1),
            "кадров проанализировано": len(frames), "доля кадров по классам": shares, "события": events,
            "среднее изменение яркости между кадрами (0-255)": round(float(np.mean(motion[1:])) if len(motion) > 1 else 0.0, 1),
            "ключевой кадр, с": round(times[worst], 1), "ключевой кадр": str(key_path),
            "timeline": timeline}


# ---------- Модель Г: тип дня по профилю ----------
def cluster_day(profile):
    m = model("g_clusters")
    t0 = time()
    x = m["scaler"].transform(np.array(profile, dtype=float).reshape(1, -1))
    c = int(m["model"].predict(x)[0])
    dist = float(np.linalg.norm(x - m["model"].cluster_centers_[c]))
    api_log.add_model("Модель Г", "KMeans.predict", t0, {"профиль, авт./ч": profile, "после StandardScaler": x[0].tolist()},
                      {"кластер": c, "расстояния до центров": m["model"].transform(x)[0].tolist()})
    return {"модель": "Г - тип дня по профилю загрузки (KMeans, k=3)", "кластер": m["names"][c],
            "расстояние до центра": round(dist, 2), "порог нетипичности": round(m["threshold"], 2),
            "нетипичный день": dist > m["threshold"], "суммарный трафик за сутки": int(sum(profile)),
            "типовой профиль кластера": m["centers"].loc[c].round().astype(int).tolist()}


# ---------- Модель Д: рекомендации маршрутов ----------
def _route_info(r):
    row = ROUTES.loc[r]
    return {"маршрут": int(r), "вид": row["type"], "через районы": row["via"], "интервал, мин": int(row["interval_min"])}


def recommend_for_passenger(passenger_id, exclude=(), k=5):
    m = model("d_recsys")
    pos = np.where(m["users"] == passenger_id)[0]
    if not len(pos):  # холодный старт: о пассажире ничего не известно, предлагаем самые популярные маршруты
        riders = (m["R"] > 0).sum(0)
        top = [j for j in np.argsort(-riders) if m["items"][j] not in exclude][:k]
        return {"модель": "Д - популярные маршруты (нового пассажира нет в данных)", "пассажир": int(passenger_id),
                "уже ездит на": [], "рекомендации": [_route_info(m["items"][j]) for j in top]}
    u = pos[0]
    t0 = time()
    scores = m["model"].scores(m["R"])[u].astype(float)
    api_log.add_model("Модель Д", f"{m['name']}.scores", t0,
                      {"пассажир": int(passenger_id), "ln(1 + число поездок) по маршрутам":
                       {int(r): float(v) for r, v in zip(m["items"], m["R"][u]) if v > 0}},
                      {"оценка каждого маршрута": {int(r): round(float(v), 4) for r, v in zip(m["items"], scores)}})
    scores[m["R"][u] > 0] = -np.inf
    for r in exclude:
        scores[m["items"] == r] = -np.inf
    top = np.argsort(-scores)[:k]
    used = [int(r) for r in m["items"][m["R"][u] > 0]]
    return {"модель": f"Д - рекомендации маршрутов ({m['name']})", "пассажир": int(passenger_id),
            "уже ездит на": used, "рекомендации": [_route_info(m["items"][j]) for j in top]}


def alternatives_for_route(route, k=5):
    """Маршрут перекрыт: для каждого его пассажира строим рекомендации без этого маршрута и считаем,
    какие маршруты рекомендуются чаще всего."""
    m = model("d_recsys")
    j = np.where(m["items"] == route)[0]
    if not len(j):
        raise ValueError(f"Нет маршрута {route}")
    j = j[0]
    riders = np.where(m["R"][:, j] > 0)[0]
    t0 = time()
    S = m["model"].scores(m["R"])[riders].astype(float)
    api_log.add_model("Модель Д", f"{m['name']}.scores", t0,
                      {"перекрытый маршрут": int(route), "пассажиры маршрута": m["users"][riders].tolist()},
                      {"shape": list(S.shape), "средняя оценка маршрута по этим пассажирам":
                       {int(r): round(float(v), 4) for r, v in zip(m["items"], S.mean(0))}})
    S[m["R"][riders] > 0] = -np.inf
    S[:, j] = -np.inf
    counts = pd.Series(np.argsort(-S, 1)[:, :3].ravel()).value_counts()
    rec = []
    for idx, cnt in counts.head(k).items():
        info = _route_info(m["items"][idx])
        info["доля пассажиров, %"] = round(100 * cnt / len(riders))
        rec.append(info)
    return {"модель": f"Д - альтернативы для пассажиров маршрута ({m['name']})", "перекрытый маршрут": int(route),
            "пассажиров маршрута": int(len(riders)), "рекомендации": rec}
