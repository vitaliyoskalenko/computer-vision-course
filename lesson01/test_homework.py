"""Тести ДЗ 1, частина 2: режими f (дзеркало) і t (дата/час) потрапляють у ЗАПИСАНЕ відео.

Запуск без pytest:  python lesson01/test_homework.py      (працює і з pytest)

Камера не потрібна: беремо кадри з data/vtest.avi, проганяємо через process() з 02_video_io.py,
пишемо через VideoSink (mp4v, як у демо), читаємо файл назад і порівнюємо.
mp4v стискає з втратами (середня похибка ~2–3.5 на піксель), тому порівнюємо не піксель-в-піксель,
а «до якого еталону кадр ближчий» з порогом 6.
"""

import importlib.util
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from cvkit import VideoSink, VideoSource

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("video_io", Path(__file__).parent / "02_video_io.py")
video_io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(video_io)

NOW = datetime(2026, 12, 10, 12, 34, 56, 789000)


def frames(n=10):
    with VideoSource(ROOT / "data" / "vtest.avi") as src:
        return [f for _, f in zip(range(n), src)]


def record_and_read(processed: list[np.ndarray]) -> list[np.ndarray]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rec.mp4"
        with VideoSink(path, fps=10) as sink:
            for f in processed:
                sink.write(f)
        with VideoSource(str(path)) as src:
            return list(src)


def mad(a, b) -> float:
    return float(np.mean(cv2.absdiff(a, b)))


def test_flip_in_recording():
    src = frames()
    rec = record_and_read([video_io.process(f, False, False, flip=True) for f in src])
    assert len(rec) == len(src)
    for orig, got in zip(src, rec):
        # записаний кадр майже збігається з віддзеркаленим оригіналом і явно відрізняється від неперевернутого
        assert mad(got, cv2.flip(orig, 1)) < 6.0
        assert mad(got, orig) > 3 * mad(got, cv2.flip(orig, 1))


def test_timestamp_in_recording():
    src = frames()
    rec = record_and_read([video_io.process(f, False, False, stamp=True, now=NOW) for f in src])
    h = src[0].shape[0]
    for orig, got in zip(src, rec):
        band = slice(h - 35, h - 5)                      # нижня смуга, де стоїть дата/час
        assert mad(got[band, 10:250], orig[band, 10:250]) > 10  # плашка з текстом є у записі
        assert got[band, 10:250].mean() < 60                     # і вона темна з білим текстом
        assert mad(got[: h - 60], orig[: h - 60]) < 6.0         # решта кадру не зіпсована


def test_flip_then_timestamp_text_not_mirrored():
    """Дата пишеться ПІСЛЯ дзеркала: текст лишається в лівому нижньому куті й читається нормально."""
    f = frames(1)[0]
    both = video_io.process(f, False, False, flip=True, stamp=True, now=NOW)
    expected = video_io.draw_timestamp(cv2.flip(f, 1), NOW)
    assert np.array_equal(both, expected)


def test_process_does_not_modify_camera_buffer():
    f = frames(1)[0]
    before = f.copy()
    video_io.process(f, False, False, stamp=True, now=NOW)
    assert np.array_equal(f, before)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("OK ", t.__name__)
    print(f"Усі {len(tests)} тести пройдено.")
