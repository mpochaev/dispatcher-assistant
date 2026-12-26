"""Веб-приложение «Виртуальный ассистент диспетчера городского транспорта».
Запуск: streamlit run app.py
"""
import json
import re
from datetime import datetime, time as dtime
from pathlib import Path

import pandas as pd
import streamlit as st

from assistant import api_log, chains, external, ml_tools, tools
from assistant.agents import Assistant, compact
from assistant.config import DEFAULT_CITY, DIALOG_WINDOW, GIGACHAT_CREDENTIALS, LOGS, ROOT, SITUATION_WINDOW, UPLOADS
from assistant.log import read_log
from assistant.rag import KnowledgeBase

st.set_page_config(page_title="Ассистент диспетчера", layout="wide")

TYPES = {"image": ["jpg", "jpeg", "png"], "video": ["mp4", "avi", "mov", "webm"],
         "audio": ["wav", "mp3", "ogg", "m4a"], "table": ["csv", "xlsx"], "doc": ["txt", "pdf", "docx", "md"]}
KINDS = {"image": "фото", "video": "видео", "audio": "аудио", "table": "таблица", "doc": "документ"}
DEFAULT_Q = {"image": "Что происходит на кадре с камеры и что делать диспетчеру?",
             "video": "Проанализируй видео с камеры: были ли происшествия?",
             "table": "Проанализируй таблицу замеров за сутки: какой это тип дня?",
             "doc": "Кратко перескажи загруженный документ"}


@st.cache_resource(show_spinner="Загрузка базы знаний...")
def knowledge_base():
    return KnowledgeBase()


if "assistant" not in st.session_state:
    st.session_state.assistant = Assistant(knowledge_base())
    st.session_state.messages = []
    st.session_state.last_file = None
A = st.session_state.assistant


def file_type(name):
    ext = name.rsplit(".", 1)[-1].lower()
    return next((t for t, exts in TYPES.items() if ext in exts), None)


def save_upload(f):
    path = UPLOADS / f.name
    path.write_bytes(f.getvalue())
    return path


def plain_md(text):
    """Заголовки markdown (# ...) показываем жирным текстом, чтобы они не были огромными."""
    return re.sub(r"^#{1,6}\s*(.+)$", r"**\1**", text, flags=re.M)


def show_ml(ml):
    """Отображение результата ML-модели: таблица/график/картинка в зависимости от модели."""
    if "профиль" in ml:
        st.line_chart(pd.DataFrame({"прогноз, авт./ч": ml["профиль"]}), x_label="час", y_label="авт./ч", height=220)
    if "timeline" in ml:
        tl = ml["timeline"].set_index("t, с")
        c1, c2 = st.columns(2)
        c1.caption("Вероятность класса на кадре")
        c1.line_chart(tl[["вероятность"]], height=180)
        c2.caption("Движение (разность соседних кадров)")
        c2.line_chart(tl[["движение"]], height=180)
        st.image(ml["ключевой кадр"], caption=f"Ключевой кадр, {ml['ключевой кадр, с']} с", width=360)
    if "предупреждение" in ml:
        st.warning(ml["предупреждение"])
    if "вероятности" in ml:
        st.bar_chart(pd.Series(ml["вероятности"], name="вероятность"), horizontal=True, height=180)
    if "рекомендации" in ml:
        st.dataframe(pd.DataFrame(ml["рекомендации"]), hide_index=True)
    if "типовой профиль кластера" in ml and "профиль_дня" in ml:
        st.line_chart(pd.DataFrame({"этот день": ml["профиль_дня"], "типовой": ml["типовой профиль кластера"]}),
                      height=200)
    st.json(compact(ml), expanded=2)


def show_details(r):
    if r.get("attachment_view"):
        kind, path = r["attachment_view"]
        if kind == "image":
            st.image(path, width=360)
    if r.get("ml"):
        with st.expander(f"Результат ML-модели: {r['ml']['модель']}", expanded=True):
            show_ml(r["ml"])
    if r.get("data"):
        with st.expander("Внешние данные"):
            d = r["data"]
            if "маршруты" in d:
                st.dataframe(pd.DataFrame(d["маршруты"]), hide_index=True)
            else:
                st.json({k: v for k, v in d.items() if k != "профиль"}, expanded=2)
    if r.get("sources"):
        with st.expander(f"Источники RAG ({len(r['sources'])})"):
            for s in r["sources"]:
                st.markdown(f"**{s['rank']}. {s['source']}** - сходство {s['score']:.2f}")
                st.caption(plain_md(s["text"][:700]))
    with st.expander(f"Ход работы агентов ({r.get('llm')}, {r.get('seconds')} с)"):
        main = ("шаг", "LLM", "время, с")
        st.dataframe(pd.DataFrame([{
            "шаг": t["шаг"], "время, с": str(t.get("время, с", "")),
            "подробности": "; ".join(f"{k}: {v}" for k, v in t.items() if k not in main)} for t in r.get("trace", [])]),
            hide_index=True)
    if r.get("audio"):
        st.audio(r["audio"], format="audio/wav")


def show_api(calls):
    """Вкладка «API-трейс»: сначала сводка вызовов, затем сырые запрос и ответ отдельно для каждой модели."""
    st.dataframe(pd.DataFrame([{"№": str(i), "модель / сервис": c["service"], "шаг": c["step"] or c["url"][:45],
                                "что произошло": api_log.describe(c), "статус": str(c["status"]),
                                "время, с": f"{c['seconds']:.2f}", "вызов": f"{c['method']} {c['url']}"}
                               for i, c in enumerate(calls, 1)]), hide_index=True)
    c1, c2 = st.columns([3, 1])
    pretty = c1.toggle("Форматировать JSON (выключить - строка как в запросе)", value=True)
    c2.download_button("Скачать трейс", json.dumps(calls, ensure_ascii=False, indent=2), "api_trace.json",
                       mime="application/json")

    def raw(text):
        try:
            return json.dumps(json.loads(text), ensure_ascii=False, indent=2) if pretty else text
        except ValueError:
            return text
    services = list(dict.fromkeys(c["service"] for c in calls))
    for tab, service in zip(st.tabs(services), services):
        with tab:
            for i, c in enumerate(calls, 1):
                if c["service"] != service:
                    continue
                note = api_log.describe(c)
                title = " - ".join(x for x in (c["step"], note) if x) or c["url"]
                with st.expander(f"{i}. {title} ({c['status']}, {c['seconds']} с)"):
                    st.code(f"{c['method']} {c['url']}", language=None, wrap_lines=True)
                    left, right = st.columns(2)
                    for col, title, part in ((left, "Запрос", "request"), (right, "Ответ", "response")):
                        col.markdown(f"**{title}**")
                        col.code(raw(c[part]) or "(пусто)", language="json", wrap_lines=True)
                        if c[f"{part}_headers"]:
                            col.caption("HTTP-заголовки (ключ скрыт)")
                            col.code("\n".join(f"{k}: {v}" for k, v in c[f"{part}_headers"].items()), language="http",
                                     wrap_lines=True)


def ask(question, attachment=None, first_call=None):
    """first_call - с какого вызова начинать трейс (для голосового вопроса - с распознавания речи)."""
    first_call = len(api_log.CALLS) if first_call is None else first_call
    st.session_state.messages.append({"role": "user", "content": question,
                                      "file": attachment["name"] if attachment else None})
    with st.spinner("Агенты работают..."):
        r = A.ask(question, attachment=attachment, mode=st.session_state.mode, llm_mode=st.session_state.llm)
    if attachment and attachment["type"] == "image":
        r["attachment_view"] = ("image", attachment["path"])
    if r.get("ml") and "кластер" in r["ml"] and r.get("data", {}).get("профиль"):
        r["ml"]["профиль_дня"] = r["data"]["профиль"]
    if st.session_state.tts:
        from assistant.speech import synthesize
        with st.spinner("Синтез речи..."):
            r["audio"] = synthesize(r["answer"])
    r["api"] = api_log.CALLS[first_call:]
    st.session_state.messages.append({"role": "assistant", "content": r["answer"], "result": r})


def dialog_json():
    msgs = [{"role": m["role"], "content": m["content"], "file": m.get("file"),
             "model": m.get("result", {}).get("ml", {}).get("модель") if m.get("result") else None}
            for m in st.session_state.messages]
    return json.dumps({"saved": datetime.now().isoformat(timespec="seconds"), "messages": msgs},
                      ensure_ascii=False, indent=2)


# ---------------- Боковая панель ----------------
with st.sidebar:
    st.header("Ассистент диспетчера")
    st.radio("Языковая модель", ["Авто", "GigaChat", "Локальная"], key="llm",
             help="Авто: GigaChat, если задан ключ; при сбое - локальная Qwen3.5")
    st.caption(f"Ключ GigaChat: {'задан' if GIGACHAT_CREDENTIALS else 'не задан (.env)'}")
    st.selectbox("Режим", ["Авто", "ML-модели", "База знаний (RAG)", "Внешние данные"], key="mode",
                 help="Авто: агента выбирает цепочка маршрутизации")
    st.checkbox("Озвучивать ответы (Silero TTS)", key="tts")

    st.subheader("Файл")
    up = st.file_uploader("Фото, видео, аудио, таблица или документ",
                          type=sum(TYPES.values(), []), label_visibility="collapsed")
    if up:
        kind = file_type(up.name)
        path = save_upload(up)
        st.caption(f"Тип: {KINDS.get(kind, 'неизвестный')}")
        if kind == "doc" and st.button("Добавить в базу знаний"):
            n = knowledge_base().add_file(path)
            A.kb = knowledge_base()
            st.success(f"Добавлено фрагментов: {n}")
        if kind == "audio" and st.button("Распознать и спросить"):
            from assistant.speech import transcribe
            first = len(api_log.CALLS)
            with st.spinner("Распознавание речи (Whisper)..."):
                ask(transcribe(path), first_call=first)
        if kind in ("image", "video", "table", "doc") and st.button("Анализировать файл"):
            ask(DEFAULT_Q[kind], {"type": kind, "path": str(path), "name": up.name})
            st.session_state.last_file = up.file_id

    st.subheader("Голосовой вопрос")
    voice = st.audio_input("Запись с микрофона", label_visibility="collapsed")
    if voice is not None and st.session_state.get("last_voice") != voice.file_id:
        st.session_state.last_voice = voice.file_id
        vpath = UPLOADS / "voice.wav"
        vpath.write_bytes(voice.getvalue())
        from assistant.speech import transcribe
        first = len(api_log.CALLS)
        with st.spinner("Распознавание речи (Whisper)..."):
            text = transcribe(vpath)
        st.caption(f"Распознано: {text}")
        if text:
            ask(text, first_call=first)

    st.subheader("Веб-страница в базу знаний")
    url = st.text_input("URL", placeholder="https://...", label_visibility="collapsed")
    if url and st.button("Загрузить страницу"):
        with st.spinner("Загрузка страницы..."):
            st.success(f"Добавлено фрагментов: {knowledge_base().add_url(url)}")

    st.subheader("Диалог")
    st.caption(f"Окно диалога: {min(len(A.dialog.messages), DIALOG_WINDOW)} из {len(A.dialog.messages)} сообщ. "
               f"(k={DIALOG_WINDOW}); окно ситуации: {min(len(A.situation.messages), SITUATION_WINDOW)} "
               f"(k={SITUATION_WINDOW})")
    c1, c2 = st.columns(2)
    if c1.button("Очистить"):
        A.clear()
        st.session_state.messages = []
        st.rerun()
    if c2.download_button("Сохранить", dialog_json(), file_name=f"dialog_{datetime.now():%Y%m%d_%H%M}.json",
                          mime="application/json"):
        (LOGS / "dialogs" / f"dialog_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(dialog_json(), encoding="utf-8")

# ---------------- Вкладки ----------------
tab_chat, tab_api, tab_prompts, tab_ml, tab_kb, tab_log = st.tabs(
    ["Ассистент", "API-трейс", "Промпты", "ML-модели", "База знаний", "Журнал и качество"])

with tab_chat:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            if m.get("file"):
                st.caption(f"Вложение: {m['file']}")
            st.markdown(plain_md(m["content"]))
            if m.get("result"):
                show_details(m["result"])
    question = st.chat_input("Вопрос или сообщение для диспетчера")
    if question:
        att = None
        if up and st.session_state.last_file != up.file_id and file_type(up.name) in ("image", "video", "table", "doc"):
            att = {"type": file_type(up.name), "path": str(UPLOADS / up.name), "name": up.name}
            st.session_state.last_file = up.file_id
        ask(question, att)
        st.rerun()

with tab_api:
    answered = [(m["result"]["question"], m["result"]["api"]) for m in st.session_state.messages if m.get("result")]
    if not answered:
        st.info("Задайте вопрос ассистенту - здесь появятся сырые запросы и ответы LLM, внешних API и ML-моделей")
    else:
        n = st.selectbox("Запрос диспетчера", range(len(answered)), index=len(answered) - 1,
                         format_func=lambda i: f"{i + 1}. {answered[i][0]} ({len(answered[i][1])} вызовов)")
        show_api(answered[n][1])

with tab_prompts:
    st.caption("Шаблоны промптов всех цепочек. В фигурных скобках - пропуски, которые заполняет программа.")
    for title, prompt, framework, technique in chains.PROMPTS:
        with st.expander(f"{title} - {framework}" + (f"; {technique}" if technique != "-" else "")):
            for m in prompt.messages:
                text = m.prompt.template if hasattr(m, "prompt") else f"(сообщения из переменной {m.variable_name})"
                role = {"System": "system", "Human": "user"}.get(type(m).__name__.replace("MessagePromptTemplate", ""), "")
                st.code(f"{role}\n{text}".strip(), language=None, wrap_lines=True)
    with st.expander("Части, которые программа подставляет в шаблоны"):
        for name, text in chains.PARTS:
            st.markdown(f"`{name.split(',')[0]}`{name[len(name.split(',')[0]):]}")
            st.code(text.strip(), language=None, wrap_lines=True)
    with st.expander("Описания функций для GigaChat (поле functions)"):
        st.json(tools.ML_TOOLS + tools.DATA_TOOLS, expanded=2)

with tab_ml:
    st.subheader("Модель А: прогноз загрузки магистрали")
    c = st.columns(5)
    d = c[0].date_input("Дата", datetime.now().date())
    h = c[1].number_input("Час", 0, 23, 8)
    w = c[2].selectbox("Погода", ["ясно", "облачно", "дождь", "снег", "туман"])
    temp = c[3].number_input("Температура, °C", -40.0, 40.0, 0.0)
    hol = c[4].checkbox("Праздник")
    b1, b2 = st.columns(2)
    if b1.button("Запустить прогноз", type="primary"):
        res = ml_tools.forecast_traffic(datetime.combine(d, dtime(h)), {"weather": w, "temp_c": temp,
                                        "rain_1h": 2.0 if w == "дождь" else 0.0, "clouds_all": 80}, hol)
        st.session_state.forecast = res
    if b2.button(f"Прогноз с погодой Open-Meteo ({DEFAULT_CITY})"):
        when = datetime.combine(d, dtime(h))
        weather = external.get_weather(DEFAULT_CITY, when)
        st.session_state.forecast = ml_tools.forecast_traffic(when, weather, hol)
    if "forecast" in st.session_state:
        f = st.session_state.forecast
        m1, m2, m3 = st.columns(3)
        m1.metric("Интенсивность, авт./ч", f["интенсивность, авт./ч"])
        m2.metric("Уровень загрузки", f["уровень загрузки"])
        m3.metric("Пиковый час", f"{f['пиковый час дня']}:00")
        show_ml(f)

    st.subheader("Модель Б: классификация сообщения")
    msg = st.text_input("Текст сообщения", "Водитель 15 маршрута: не работает светофор на перекрёстке")
    if st.button("Классифицировать"):
        show_ml(ml_tools.classify_message(msg))

    st.subheader("Модель В: изображение / видео с камеры")
    if up and file_type(up.name) in ("image", "video"):
        if st.button(f"Распознать {up.name}"):
            p = UPLOADS / up.name
            show_ml(ml_tools.classify_image(p) if file_type(up.name) == "image" else ml_tools.analyze_video(p))
    else:
        st.caption("Загрузите фото или видео на боковой панели")

    st.subheader("Модель Д: рекомендации маршрутов")
    c = st.columns(3)
    pid = c[0].number_input("Пассажир (id)", 1, 800, 105)
    excl = c[1].number_input("Исключить маршрут (0 - нет)", 0, 99, 0)
    route = c[2].number_input("Перекрытый маршрут", 1, 99, 12)
    r1, r2 = st.columns(2)
    if r1.button("Рекомендовать пассажиру"):
        show_ml(ml_tools.recommend_for_passenger(int(pid), exclude=[int(excl)] if excl else []))
    if r2.button("Альтернативы перекрытому маршруту"):
        try:
            show_ml(ml_tools.alternatives_for_route(int(route)))
        except ValueError as e:
            st.warning(str(e))

    st.subheader("Сравнение моделей (из отчёта об обучении)")
    tables = ROOT / "reports" / "tables"
    for name, title in [("a_models", "А - регрессия"), ("b_models", "Б - классификация текста"),
                        ("v_models", "В - CNN"), ("g_models", "Г - кластеризация"), ("d_models", "Д - рекомендации")]:
        if (tables / f"{name}.csv").exists():
            with st.expander(title):
                st.dataframe(pd.read_csv(tables / f"{name}.csv"), hide_index=True)

with tab_kb:
    kb = knowledge_base()
    st.write("Документы в базе знаний:", ", ".join(kb.list_documents()))
    q = st.text_input("Поиск по базе знаний", "что делать при гололёде")
    if q:
        for s in kb.search(q, 4):
            st.markdown(f"**{s['rank']}. {s['source']}** - сходство {s['score']:.2f}")
            st.caption(plain_md(s["text"]))

with tab_log:
    log = read_log()
    if log.empty:
        st.info("Журнал пуст")
    else:
        c = st.columns(4)
        c[0].metric("Запросов", len(log))
        c[1].metric("Успешных", f"{log['ok'].mean():.0%}")
        c[2].metric("Среднее время, с", f"{log['seconds'].mean():.1f}")
        c[3].metric("С ML-моделью", int(log["ml"].notna().sum()))
        names = {"time": "время", "question": "вопрос", "attachment": "вложение", "mode": "режим", "llm": "LLM",
                 "intent": "агент", "tool": "инструмент", "ml": "результат модели", "sources": "источники RAG",
                 "answer": "ответ", "seconds": "время, с", "ok": "успешно", "error": "ошибка", "steps": "шаги", "answer_len": "длина ответа"}
        st.dataframe(log.iloc[::-1].rename(columns=names).fillna(""), hide_index=True)
    ev = ROOT / "reports" / "tables" / "eval_summary.csv"
    if ev.exists():
        st.subheader("Оценка на демонстрационных сценариях")
        st.dataframe(pd.read_csv(ev), hide_index=True)
