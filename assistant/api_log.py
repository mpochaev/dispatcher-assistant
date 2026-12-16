"""API-трейс: сырые запросы и ответы LLM, внешних сервисов и всех моделей проекта.

GigaChat и Open-Meteo пишутся на уровне HTTP-клиента (перехватчики httpx и requests), локальная модель -
на уровне вызова llama.cpp, модели А-Д, эмбеддинги и речь - в месте вызова модели. Ключи и токены заменяются на ***. Записи хранятся в памяти и в logs/api_trace.jsonl.
"""
import json
import re
from datetime import datetime
from time import time

from assistant.config import LOGS

CALLS = []
STEP = {"name": ""}  # какая цепочка сейчас обращается к LLM
TRACE_FILE = LOGS / "api_trace.jsonl"
SECRET_HEADERS = ("authorization", "cookie", "set-cookie")


def mask(headers):
    """Вместо ключа и cookie пишем ***, у Authorization оставляем только тип («Bearer ***»)."""
    out = dict(headers)
    for k in out:
        if k.lower() in SECRET_HEADERS:
            out[k] = out[k].split()[0] + " ***" if k.lower() == "authorization" else "***"
    return out


def add(service, method, url, status, seconds, request, response, req_headers=None, resp_headers=None):
    response = re.sub(r'("access_token"\s*:\s*")[^"]+', r"\1***", response)
    record = {"time": datetime.now().isoformat(timespec="milliseconds"), "service": service,
              "step": STEP["name"] if service in ("GigaChat", "Локальная LLM") else "", "method": method,
              "url": str(url), "status": status, "seconds": round(seconds, 2),
              "request_headers": mask(req_headers or {}), "request": request,
              "response_headers": mask(resp_headers or {}), "response": response}
    CALLS.append(record)
    with open(TRACE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def httpx_hook(response):
    """Перехватчик ответа httpx - через него идут все запросы библиотеки gigachat."""
    response.read()
    r = response.request
    add("GigaChat", r.method, r.url, response.status_code, response.elapsed.total_seconds(),
        r.content.decode("utf-8", "replace"), response.text, r.headers, response.headers)


def requests_hook(response, *args, **kwargs):
    """Перехватчик ответа requests - погода Open-Meteo."""
    r = response.request
    add("Open-Meteo", r.method, r.url, response.status_code, response.elapsed.total_seconds(),
        r.body or "", response.text, r.headers, response.headers)


def watch_llama(llama, model):
    """Оборачивает вызов llama.cpp: в трейс попадает готовый промпт со служебными токенами и ответ."""
    original = llama.create_completion

    def create_completion(prompt, **kw):
        t0 = time()
        result = original(prompt, **kw)
        text = prompt if isinstance(prompt, str) else llama.detokenize(prompt, special=True).decode("utf-8", "replace")
        params = {k: v for k, v in kw.items() if isinstance(v, (int, float, str))}
        add("Локальная LLM", "CALL", f"llama.cpp create_completion, {model}", "ok",
            time() - t0, json.dumps({"prompt": text, **params}, ensure_ascii=False),
            json.dumps(result, ensure_ascii=False))
        return result
    llama.create_completion = create_completion


def add_model(service, call, t0, request, response):
    """Вызов модели внутри приложения (без сети): что подано на вход и что она вернула."""
    add(service, "CALL", call, "ok", time() - t0, json.dumps(request, ensure_ascii=False, default=str),
        json.dumps(response, ensure_ascii=False, default=str))


def describe(call):
    """Короткая пометка, что было в запросе: переданы функции, модель вызвала функцию, возвращён результат."""
    if "oauth" in call["url"]:
        return "получение токена"
    try:
        req, resp = json.loads(call["request"] or "{}"), json.loads(call["response"])
    except ValueError:
        return ""
    notes = []
    if call["service"] == "GigaChat":
        for c in resp.get("choices", []):
            fc = c["message"].get("function_call")
            notes.append(f"модель вызвала {fc['name']}" if fc else "текстовый ответ")
        if any(m.get("role") == "function" for m in req.get("messages", [])):
            notes.append("передан результат функции")
        elif req.get("functions"):
            notes.append("переданы функции: " + ", ".join(f["name"] for f in req["functions"]))
    return "; ".join(notes)
