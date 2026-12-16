"""Настройки приложения. Секреты (ключ GigaChat) берутся из файла .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
KB_DIR = DATA / "knowledge_base"
INDEX_DIR = DATA / "faiss_index"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
UPLOADS = ROOT / "uploads"
for p in (LOGS, UPLOADS, LOGS / "dialogs"):
    p.mkdir(parents=True, exist_ok=True)

GIGACHAT_CREDENTIALS = os.getenv("GIGACHAT_CREDENTIALS", "").strip()
GIGACHAT_SCOPE = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
GIGACHAT_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat-3-Ultra")
GIGACHAT_URL = "https://api.giga.chat/v1"  # новый адрес API, GigaChat-3 работает только на нём

# Локальная модель: Qwen3.5-4B в формате GGUF (квантование Q4_K_M), запуск через llama.cpp
LOCAL_REPO = os.getenv("LOCAL_REPO", "unsloth/Qwen3.5-4B-GGUF")
LOCAL_FILE = os.getenv("LOCAL_FILE", "Qwen3.5-4B-Q4_K_M.gguf")
LOCAL_N_CTX = 4096

EMBEDDINGS_MODEL = "cointegrated/rubert-tiny2"
WHISPER_MODEL = "small"
SILERO_SPEAKER = "xenia"

DEFAULT_CITY = os.getenv("DEFAULT_CITY", "Москва")
DIALOG_WINDOW = 6     # контекстное окно 1: последние сообщения диалога
SITUATION_WINDOW = 3  # контекстное окно 2: последние результаты ML-моделей
