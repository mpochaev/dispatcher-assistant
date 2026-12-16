"""Логирование запросов в logs/requests.jsonl (одна строка JSON на запрос)."""
import json
from datetime import datetime

import pandas as pd

from assistant.config import LOGS

LOG_FILE = LOGS / "requests.jsonl"


def log_request(record):
    record = {"time": datetime.now().isoformat(timespec="seconds"), **record}
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_log():
    if not LOG_FILE.exists():
        return pd.DataFrame()
    return pd.read_json(LOG_FILE, lines=True)
