"""Две LLM: облачная GigaChat и локальная Qwen3.5 (GGUF, llama.cpp). Выбор - в интерфейсе или по правилу."""
import os
from functools import lru_cache

from huggingface_hub import hf_hub_download
from langchain_community.chat_models import ChatLlamaCpp
from langchain_gigachat.chat_models import GigaChat

from assistant import api_log
from assistant.config import (GIGACHAT_CREDENTIALS, GIGACHAT_MODEL, GIGACHAT_SCOPE, GIGACHAT_URL, LOCAL_FILE,
                              LOCAL_N_CTX, LOCAL_REPO)

NAMES = {"gigachat": f"GigaChat ({GIGACHAT_MODEL})", "local": f"{LOCAL_FILE.split('-Q4')[0]} (локально, llama.cpp)"}


@lru_cache
def get_llm(kind):
    if kind == "gigachat":
        if not GIGACHAT_CREDENTIALS:
            raise RuntimeError("Не задан ключ GIGACHAT_CREDENTIALS в файле .env")
        llm = GigaChat(credentials=GIGACHAT_CREDENTIALS, scope=GIGACHAT_SCOPE, model=GIGACHAT_MODEL,
                       base_url=GIGACHAT_URL, verify_ssl_certs=False, temperature=0.2, timeout=90,
                       max_retries=3, retry_backoff_factor=1)  # 429: бесплатный тариф не любит частые запросы
        for client in (llm._client._client, llm._client._auth_client):  # запросы к модели и получение токена
            client.event_hooks["response"].append(api_log.httpx_hook)
        return llm
    path = hf_hub_download(LOCAL_REPO, LOCAL_FILE)  # при первом запуске скачивается ~2,7 ГБ
    llm = ChatLlamaCpp(model_path=path, n_ctx=LOCAL_N_CTX, n_threads=min(8, os.cpu_count() or 4),
                       temperature=0.2, max_tokens=500, repeat_penalty=1.08,  # штраф за повторы: без него модель зацикливалась
                       streaming=False, verbose=False)
    api_log.watch_llama(llm.client, LOCAL_FILE)
    return llm


def choose(mode):
    """Правило выбора в режиме «Авто»: GigaChat, если задан ключ; иначе локальная модель.
    Если GigaChat не ответил (сеть, лимит токенов), оркестратор переключается на локальную модель."""
    if mode == "GigaChat":
        return "gigachat"
    if mode == "Локальная":
        return "local"
    return "gigachat" if GIGACHAT_CREDENTIALS else "local"
