"""Файлы для демонстрации и проверки приложения (папка demo/).

- camera_incident.mp4 - ролик, склеенный из тестовых кадров TrafficNet (модель их не видела при обучении):
  0-10 с свободная дорога, 10-20 с плотный поток, 20-30 с ДТП. Нужен, чтобы проверить обнаружение события;
- mkad_kashirskoe.webm - настоящее видео (развязка МКАД и Каширского шоссе, Wikimedia Commons, CC BY 4.0,
  автор Artyom Svetlov), скачивается отдельно;
- day_workday.csv, day_snowstorm.csv - почасовые замеры за двое суток из набора Metro Interstate;
- photo_*.jpg - тестовые фото из TrafficNet;
- voice_question.wav - голосовой вопрос (синтезирован Silero голосом aidar).
Запуск: python -m ml.make_demo_files
"""
import shutil

import cv2
import numpy as np

from ml.common import RAW, ROOT
from ml.model_a_traffic import load_clean

DEMO = ROOT / "demo"
TEST = RAW / "trafficnet_dataset_v1" / "test"


def make_video(fps=10, size=(640, 480)):
    seq = [("sparse_traffic", 5), ("dense_traffic", 5), ("accident", 5)]
    out = cv2.VideoWriter(str(DEMO / "camera_incident.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for cls, n in seq:
        files = sorted((TEST / cls).glob("*.jpg"))[10:10 + n]
        for f in files:
            img = cv2.resize(cv2.imread(str(f)), size)
            for k in range(2 * fps):  # 2 секунды на кадр, лёгкое «приближение» как у поворотной камеры
                z = 1 + 0.04 * k / (2 * fps)
                M = cv2.getRotationMatrix2D((size[0] / 2, size[1] / 2), 0, z)
                out.write(cv2.warpAffine(img, M, size))
    out.release()
    print("demo/camera_incident.mp4 - 30 с")


def make_tables():
    df = load_clean()
    for name, date in [("day_workday", "2018-03-07"), ("day_snowstorm", "2018-01-22")]:
        day = df[df.date_time.dt.normalize() == date]
        day = day.assign(час=day.date_time.dt.hour, интенсивность=day.traffic_volume)[["час", "интенсивность"]]
        day.to_csv(DEMO / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"demo/{name}.csv - {date}, строк {len(day)}")


def copy_photos():
    for cls in ["accident", "fire", "dense_traffic", "sparse_traffic"]:
        src = sorted((TEST / cls).glob("*.jpg"))[40]
        shutil.copy(src, DEMO / f"photo_{cls}.jpg")
    print("demo/photo_*.jpg - 4 фото")


def make_voice():
    from assistant.speech import silero
    import wave
    text = "Какая загрузка магистрали ожидается завтра в восемь утра?"
    audio = silero().apply_tts(text=text, speaker="aidar", sample_rate=24000).numpy()
    with wave.open(str(DEMO / "voice_question.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())
    print("demo/voice_question.wav")


if __name__ == "__main__":
    make_video()
    make_tables()
    copy_photos()
    make_voice()
