"""Оценка качества ассистента на демонстрационных сценариях.

Для каждого сценария известны правильный агент, инструмент, класс модели, документ-источник и ключевые
слова, которые должны быть в ответе. Считаем долю совпадений и время ответа.
Запуск: python eval_scenarios.py --llm Локальная   (или --llm GigaChat; можно local / gigachat)
"""
import argparse
import gc
import time

import pandas as pd

from assistant.agents import Assistant
from assistant.config import ROOT
from assistant.rag import KnowledgeBase
from assistant.speech import transcribe, whisper

D = ROOT / "demo"
SCENARIOS = [
    dict(q="Привет! Что ты умеешь?", intent="chat", kw=["прогноз", "маршрут"]),
    dict(q="Какая загрузка магистрали ожидается завтра в 8 утра?", intent="ml", tool="forecast_traffic",
         kw=["авт"]),
    dict(q="Сделай прогноз загрузки на пятницу в 17:00 при снегопаде", intent="ml", tool="forecast_traffic",
         kw=["снег"]),
    dict(q="Водитель маршрута 34: на перекрёстке Ленина и Мира столкнулись две легковушки, перекрыта полоса",
         intent="ml", tool="classify_message", cls="ДТП", src="01_reglament_dtp", kw=["ДТП"]),
    dict(q="А что делать в этой ситуации?", follow=True, intent="rag", src="01_reglament_dtp", kw=["112", "ГИБДД"]),
    dict(q="Линейный контролёр: на Садовой не горит светофор, машины едут как попало", intent="ml",
         tool="classify_message", cls="Неисправность инфраструктуры", src="03_reglament", kw=["светофор"]),
    dict(q="Маршрут 12 перекрыт, какие маршруты предложить его пассажирам?", intent="ml",
         tool="recommend_routes", src="09_instrukciya", kw=["маршрут"]),
    dict(q="Подбери маршруты для пассажира 105", intent="ml", tool="recommend_routes", kw=["маршрут"]),
    dict(q="Что происходит на кадре с камеры?", att=("image", "photo_accident.jpg"), intent="ml",
         tool="classify_image", cls="ДТП", src="01_reglament_dtp", kw=["ДТП"]),
    dict(q="Что происходит на кадре с камеры?", att=("image", "photo_fire.jpg"), intent="ml",
         tool="classify_image", cls="возгорание", src="07_reglament_pozhar", kw=["пожар", "возгоран"]),
    dict(q="Проанализируй видео с камеры", att=("video", "camera_incident.mp4"), intent="ml",
         tool="analyze_video", cls="ДТП", src="01_reglament_dtp", kw=["ДТП"]),
    dict(q="Проанализируй видео с камеры", att=("video", "mkad_kashirskoe.webm"), intent="ml",
         tool="analyze_video", cls="плотный поток (затор)", src="02_reglament_zator", kw=["затор", "поток"]),
    dict(q="Какой это тип дня?", att=("table", "day_snowstorm.csv"), intent="data", tool="analyze_table",
         cls="праздник или нетипичный день", kw=["нетипичн", "праздник"]),
    dict(q="Какой это тип дня?", att=("table", "day_workday.csv"), intent="data", tool="analyze_table",
         cls="рабочий день", kw=["рабоч"]),
    dict(q="Что должен сделать диспетчер при отказе светофора?", intent="rag", src="03_reglament",
         kw=["5 минут", "20 км/ч"]),
    dict(q="Через сколько минут задержки выпускают резервный автобус?", intent="rag", src="02_reglament_zator",
         kw=["15"]),
    dict(q="На каком расстоянии от машины ставят знак аварийной остановки в населённом пункте по ПДД?",
         intent="rag", src="10_pdd", kw=["15"]),
    dict(q="Какая сейчас погода?", intent="data", tool="get_weather", kw=["°", "градус"]),
    dict(q="Какие трамваи идут через Северный район?", intent="data", tool="find_routes", kw=["34", "75"]),
    dict(q="Подбери альтернативные маршруты", intent="ml", tool="recommend_routes", kw=["номер"]),
    dict(q="Что делать диспетчеру, если в салон залетел дрон?", intent="rag", kw=["нет ответа", "ответа нет", "нет сведений"]),
    dict(q=None, voice="voice_question.wav", intent="ml", tool="forecast_traffic", kw=["авт"]),
]


def result_class(ml):
    if not ml:
        return None
    if "события" in ml:
        return ml["события"][0]["событие"] if ml["события"] else max(ml["доля кадров по классам"], key=ml["доля кадров по классам"].get)
    return ml.get("класс") or ml.get("кластер")


def main(llm):
    # голосовые вопросы распознаем заранее и выгружаем Whisper, чтобы не держать в памяти его и LLM сразу
    voice = {}
    for s in SCENARIOS:
        if s.get("voice"):
            t0 = time.time()
            voice[s["voice"]] = (transcribe(D / s["voice"]), time.time() - t0)
    whisper.cache_clear()
    gc.collect()
    a = Assistant(KnowledgeBase())
    rows = []
    for i, s in enumerate(SCENARIOS, 1):
        if not s.get("follow"):
            a.clear()
        q = s["q"]
        asr = None
        if s.get("voice"):
            q = asr = voice[s["voice"]][0]
            asr_time = voice[s["voice"]][1]
        att = {"type": s["att"][0], "path": str(D / s["att"][1]), "name": s["att"][1]} if s.get("att") else None
        r = a.ask(q, attachment=att, llm_mode=llm)
        ans = r["answer"].lower()
        sources = [x["source"] for x in r.get("sources", [])]
        row = {"№": i, "запрос": (f"[{s['att'][1]}] " if att else "") + (f"[голос] {asr}" if asr else q),
               "LLM": r["llm"], "агент": r.get("intent"), "агент верно": r.get("intent") == s["intent"],
               "инструмент": r.get("tool"), "инструмент верно": (r.get("tool") == s["tool"]) if "tool" in s else None,
               "результат модели": result_class(r.get("ml")),
               "класс верно": (result_class(r.get("ml")) == s["cls"]) if "cls" in s else None,
               "источник верно": any(x.startswith(s["src"]) for x in sources) if "src" in s else None,
               "ключевые слова": any(k.lower() in ans for k in s["kw"]),
               "время, с": r["seconds"] + (asr_time if asr else 0), "ответ": r["answer"]}
        rows.append(row)
        print(f"{i:2}. {row['агент']}/{row['инструмент']} {row['результат модели']} | {row['время, с']:.0f} с | "
              f"{row['запрос'][:60]}")
    df = pd.DataFrame(rows)
    tag = "gigachat" if "GigaChat" in df["LLM"].iloc[-1] else "local"
    df.to_csv(ROOT / "reports" / "tables" / f"eval_{tag}.csv", index=False, encoding="utf-8-sig")
    summary = {"LLM": df["LLM"].iloc[-1], "сценариев": len(df)}
    for col in ["агент верно", "инструмент верно", "класс верно", "источник верно", "ключевые слова"]:
        vals = df[col].dropna().astype(bool)
        summary[col] = f"{vals.sum()}/{len(vals)}"
    summary["среднее время, с"] = round(df["время, с"].mean(), 1)
    summary["медиана времени, с"] = round(df["время, с"].median(), 1)
    print(summary)
    path = ROOT / "reports" / "tables" / "eval_summary.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not old.empty:
        old = old[old["LLM"] != summary["LLM"]]
    pd.concat([old, pd.DataFrame([summary])]).to_csv(path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--llm", default="Локальная", choices=["Локальная", "GigaChat", "Авто", "local", "gigachat"])
    llm = p.parse_args().llm
    main({"local": "Локальная", "gigachat": "GigaChat"}.get(llm, llm))
