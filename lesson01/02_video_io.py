"""Заняття 1, демо 2. Читання відео з камери/файлу, вимірювання FPS і latency, запис.

Запуск:
    python lesson01/02_video_io.py                  # вебкамера 0
    python lesson01/02_video_io.py --source data/vtest.avi
    python lesson01/02_video_io.py --source 0 --width 1280 --height 720
    python lesson01/02_video_io.py --source 0 --width 1280 --height 720 --max-frames 300   # вимір для ДЗ

Клавіші:  q — вихід,  r — старт/стоп запису,  s — знімок,  g — grayscale,  b — blur,
          f — дзеркальне відображення (ДЗ),  t — дата й час на кадрі (ДЗ)

Дзеркало і дата/час застосовуються в process(), тобто ДО запису, тому потрапляють у записане відео.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from cvkit import FPSMeter, LatencyStats, Timer, VideoSink, VideoSource, draw_hud

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "lesson01"


def draw_timestamp(frame: np.ndarray, now: datetime | None = None) -> np.ndarray:
    """Дата й час у лівому нижньому куті: білий текст на темній плашці (читається на будь-якому фоні).

    Обводка «товстий чорний текст + тонкий білий» тут не годиться: у шрифтів Hershey ширина літер
    залежить від товщини, тож чорний шар «роз'їжджається» з білим.
    """
    text = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]   # до мілісекунд
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, max(0.5, frame.shape[0] / 720 * 0.8), 1
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    pad, x, y = 6, 10, frame.shape[0] - 10                                # y — базова лінія тексту
    cv2.rectangle(frame, (x - pad, y - th - pad), (x + tw + pad, y + base + pad // 2), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return frame


def process(frame, gray: bool, blur: bool, flip: bool = False, stamp: bool = False,
            now: datetime | None = None):
    """Місце для «корисної роботи» над кадром. На наступних заняттях тут буде весь pipeline.

    Порядок важливий: спершу дзеркало, потім фільтри, і лише в кінці дата/час —
    інакше текст був би віддзеркалений або розмитий.
    """
    if flip:
        frame = cv2.flip(frame, 1)          # 1 — відносно вертикальної осі (як дзеркало)
    if blur:
        frame = cv2.GaussianBlur(frame, (21, 21), 0)
    if gray:
        frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if stamp:
        if not (flip or blur or gray):
            frame = frame.copy()            # не малюємо по буферу, який повернула камера
        frame = draw_timestamp(frame, now)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="індекс камери, шлях до файлу або rtsp://...")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--flip", action="store_true", help="почати з увімкненим дзеркалом (клавіша f)")
    ap.add_argument("--timestamp", action="store_true", help="почати з датою/часом на кадрі (клавіша t)")
    ap.add_argument("--record", action="store_true", help="почати запис одразу (клавіша r)")
    ap.add_argument("--max-frames", type=int, default=0, help="зупинитись після N кадрів (0 — без обмеження)")
    ap.add_argument("--warmup", type=int, default=30,
                    help="скільки перших кадрів не враховувати в підсумку (камера «прокидається» ~0.5 с)")
    args = ap.parse_args()

    src = VideoSource(args.source, args.width, args.height)
    print(src.info())
    if args.width or args.height:
        print(f"Запитано {args.width}x{args.height}, камера віддала {src.width}x{src.height}")

    fps_meter, lat = FPSMeter(), LatencyStats()
    total_lat = LatencyStats(window=100_000)      # для підсумку: увесь прогін, без прогріву
    sink: VideoSink | None = None
    gray = blur = False
    flip, stamp = args.flip, args.timestamp
    # Для файлу витримуємо його рідний темп, для камери — читаємо так швидко, як вона віддає
    delay = 1 if src.is_camera else max(1, int(1000 / src.fps))
    n_frames, t_start = 0, None
    actual = (src.width, src.height)       # фактичний розмір — до release() (після нього cap віддає -1)

    def start_record():
        s = VideoSink(OUT / f"record_{time.strftime('%H%M%S')}.mp4", fps=src.fps)
        print("Запис почато:", s.path)
        return s

    if args.record:
        sink = start_record()

    with src:
        while True:
            with Timer() as t_read:
                frame = src.read()
            if frame is None:
                break
            actual = (frame.shape[1], frame.shape[0])

            with Timer() as t_proc:
                out = process(frame, gray, blur, flip, stamp)
            lat.add(t_read.ms + t_proc.ms)
            fps = fps_meter.tick()

            n_frames += 1
            if n_frames == args.warmup + 1:
                t_start = time.perf_counter()
            if n_frames > args.warmup:
                total_lat.add(t_read.ms + t_proc.ms)

            draw_hud(out, [
                f"{out.shape[1]}x{out.shape[0]}  FPS: {fps:5.1f}",
                f"read {t_read.ms:5.1f} ms | process {t_proc.ms:5.1f} ms",
                f"latency p95: {lat.p95:5.1f} ms",
                f"gray={gray} blur={blur} flip={flip} time={stamp}" + ("  [REC]" if sink else ""),
            ])
            if sink:
                cv2.circle(out, (out.shape[1] - 25, 25), 10, (0, 0, 255), -1)
                sink.write(out)

            cv2.imshow("Lesson 1 - video I/O", out)
            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q") or (args.max_frames and n_frames >= args.max_frames):
                break
            elif key == ord("g"):
                gray = not gray
            elif key == ord("b"):
                blur = not blur
            elif key == ord("f"):
                flip = not flip
            elif key == ord("t"):
                stamp = not stamp
            elif key == ord("s"):
                path = OUT / f"snapshot_{time.strftime('%H%M%S')}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), out)
                print("Знімок:", path)
            elif key == ord("r"):
                if sink is None:
                    sink = start_record()
                else:
                    sink.release()
                    print(f"Запис завершено: {sink.path} ({sink.frames} кадрів)")
                    sink = None

    if sink:
        sink.release()
        print(f"Запис завершено: {sink.path} ({sink.frames} кадрів)")
    cv2.destroyAllWindows()
    print("Latency (останні 300 кадрів):", lat.summary())
    if t_start and n_frames > args.warmup + 1:
        avg_fps = (n_frames - args.warmup - 1) / (time.perf_counter() - t_start)
        print(f"ПІДСУМОК: {actual[0]}x{actual[1]} | кадрів {n_frames - args.warmup} "
              f"(без {args.warmup} кадрів прогріву) | FPS {avg_fps:.1f} | {total_lat.summary()}")


if __name__ == "__main__":
    main()
