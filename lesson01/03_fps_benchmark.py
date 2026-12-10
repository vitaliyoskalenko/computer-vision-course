"""Заняття 1, демо 3. Бенчмарк: як роздільна здатність і тип обробки впливають на latency та FPS.

Запуск:  python lesson01/03_fps_benchmark.py [--source data/vtest.avi] [--frames 100]

Результат: таблиця в консолі + графік output/lesson01/benchmark.png
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from cvkit import LatencyStats, Timer, VideoSource

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "lesson01"


def load_frames(source: str, n: int) -> list[np.ndarray]:
    with VideoSource(source) as src:
        frames = []
        for f in src:
            frames.append(f)
            if len(frames) >= n:
                break
    return frames


def bench(frames, fn, warmup: int = 5) -> LatencyStats:
    for f in frames[:warmup]:
        fn(f)
    stats = LatencyStats(window=len(frames))
    for f in frames:
        with Timer() as t:
            fn(f)
        stats.add(t.ms)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(ROOT / "data" / "vtest.avi"))
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--no-yolo", action="store_true", help="пропустити тест нейромережі")
    args = ap.parse_args()

    base = load_frames(args.source, args.frames)
    print(f"Завантажено {len(base)} кадрів {base[0].shape[1]}x{base[0].shape[0]}")

    # Різні роздільні здатності (апскейл до HD/FullHD імітує сучасні камери)
    resolutions = {"480p": (854, 480), "720p": (1280, 720), "1080p": (1920, 1080)}

    # Типи «навантаження» на кадр
    ops = {
        "gray": lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
        "blur 21x21": lambda f: cv2.GaussianBlur(f, (21, 21), 0),
        "canny": lambda f: cv2.Canny(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 100, 200),
    }

    if not args.no_yolo:
        from ultralytics import YOLO
        model = YOLO("yolo26n.pt")
        ops["YOLO26n"] = lambda f: model.predict(f, imgsz=640, verbose=False)

    results = {}   # (op, res) -> LatencyStats
    print(f"\n{'операція':<12}{'розмір':<8}{'mean, ms':>10}{'p95, ms':>10}{'FPS':>8}")
    print("-" * 48)
    for op_name, fn in ops.items():
        for res_name, (w, h) in resolutions.items():
            frames = [cv2.resize(f, (w, h)) for f in base]
            s = bench(frames, fn)
            results[(op_name, res_name)] = s
            print(f"{op_name:<12}{res_name:<8}{s.mean:>10.2f}{s.p95:>10.2f}{1000 / s.mean:>8.0f}")

    # Графік: latency для кожної операції та роздільної здатності
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(ops))
    bw = 0.8 / len(resolutions)
    for i, res_name in enumerate(resolutions):
        vals = [results[(op, res_name)].mean for op in ops]
        bars = ax.bar(x + i * bw, vals, bw, label=res_name)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(x + bw * (len(resolutions) - 1) / 2, list(ops))
    ax.set_ylabel("latency per frame, ms (log scale)")
    ax.set_yscale("log")
    ax.axhline(33.3, ls="--", c="gray")
    ax.text(-0.3, 38, "33 ms = 30 FPS", color="gray", ha="left")
    ax.set_title("Cost of frame processing (CPU)")
    ax.legend()
    plt.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT / "benchmark.png", dpi=150)
    print("\nГрафік:", OUT / "benchmark.png")


if __name__ == "__main__":
    main()
