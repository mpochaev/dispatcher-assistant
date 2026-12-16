"""Речь: распознавание (faster-whisper, модель small) и синтез (Silero TTS v5_ru, голос xenia)."""
import io
import re
import wave
from functools import lru_cache
from time import time

import numpy as np
import torch

from assistant import api_log
from assistant.config import SILERO_SPEAKER, WHISPER_MODEL


@lru_cache
def whisper():
    from faster_whisper import WhisperModel
    return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")


def decode_audio(path, sr=16000):
    """Любой аудиофайл (wav, mp3, ogg, webm) -> моно float32 16 кГц. Декодирование через PyAV (ffmpeg)."""
    import av
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
    chunks = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray().ravel())
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def transcribe(path):
    audio = decode_audio(path)
    params = {"language": "ru", "vad_filter": True, "beam_size": 5}
    t0 = time()
    segments, info = whisper().transcribe(audio, **params)
    segments = list(segments)
    api_log.add_model("Whisper", f"faster-whisper {WHISPER_MODEL}.transcribe", t0,
                      {"audio": {"файл": str(path), "отсчётов": len(audio), "частота": 16000}, **params},
                      {"duration": info.duration, "segments": [
                          {"start": s.start, "end": s.end, "text": s.text, "avg_logprob": s.avg_logprob} for s in segments]})
    return " ".join(s.text.strip() for s in segments).strip()


@lru_cache
def silero():
    model, _ = torch.hub.load(repo_or_dir="snakers4/silero-models", model="silero_tts",
                              language="ru", speaker="v5_ru", trust_repo=True)
    return model


ABBR = {"ДТП": "дэ тэ пэ", "ГИБДД": "гэ и бэ дэ дэ", "ТС": "тэ эс", "ЦУП": "цуп", "ПДД": "пэ дэ дэ",
         "авт./ч": "автомобилей в час", "км/ч": "километров в час", "°C": "градусов", "%": " процентов",
         "мин.": "минут", "м/с": "метров в секунду", "№": "номер"}


def clean_for_speech(text, limit=900):
    """Убираем markdown, расшифровываем сокращения, числа пишем словами (Silero v5 цифры пропускает,
    это проверено в ЛР10), длинный ответ обрезаем по границе предложения."""
    from num2words import num2words
    text = re.sub(r"[*#`_>|]", " ", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    for a, b in ABBR.items():
        text = text.replace(a, b)
    text = re.sub(r"(\d+):(\d\d)", lambda m: f"{int(m[1])} {int(m[2])}" if m[2] != "00" else m[1], text)
    text = re.sub(r"(\d)[  ](\d{3})\b", r"\1\2", text)  # 1 500 -> 1500
    text = re.sub(r"\d+([.,]\d+)?", lambda m: num2words(float(m[0].replace(",", ".")) if m[1] else int(m[0]),
                                                         lang="ru"), text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        cut = text[:limit].rfind(".")
        text = text[:cut + 1 if cut > 0 else limit]
    return text


def synthesize(text, sample_rate=24000):
    """Возвращает WAV (байты) для воспроизведения в браузере."""
    text = clean_for_speech(text)
    parts = [p for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    t0 = time()
    audio = [silero().apply_tts(text=p, speaker=SILERO_SPEAKER, sample_rate=sample_rate).numpy() for p in parts]
    api_log.add_model("Silero TTS", "v5_ru.apply_tts", t0,
                      {"text": parts, "speaker": SILERO_SPEAKER, "sample_rate": sample_rate},
                      {"отсчётов в каждой фразе": [len(a) for a in audio]})
    pcm = (np.concatenate(audio) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()
