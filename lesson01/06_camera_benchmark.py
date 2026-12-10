"""Заняття 1, ДЗ частина 4. Бенчмарк ВЛАСНОЇ вебкамери (варіант 03_fps_benchmark.py для камери).

Для кожної роздільної здатності вимірює чотири конвеєри на живих кадрах:
    read only          — лише cap.read(), без вікна (скільки чекаємо на кадр від камери);
    camera -> screen   — read + imshow;
    camera -> YOLO26n (cpu) -> screen;
    camera -> YOLO26n (mps / cuda) -> screen   — якщо є GPU.

Запуск:
    python lesson01/06_camera_benchmark.py
    python lesson01/06_camera_benchmark.py --frames 200 --resolutions 1280x720
    python lesson01/06_camera_benchmark.py --no-yolo

Результат: таблиця в консолі, output/lesson01/camera_benchmark.{md,json,png}
"""

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from cvkit import FPSMeter, LatencyStats, Timer, VideoSource, draw_hud

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "lesson01"
WIN = "Lesson 1 - camera benchmark"


def gpu_device() -> str | None:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


def run_pipeline(src: VideoSource, name: str, fn, frames: int, warmup: int, show: bool) -> dict:
    """Ганяє один конвеєр: warmup кадрів не рахуємо, далі frames кадрів з вимірюванням."""
    read, proc, loop = (LatencyStats(window=frames) for _ in range(3))
    fps_meter = FPSMeter()
    t0, size = None, None
    for i in range(warmup + frames):
        t_loop = time.perf_counter()
        with Timer() as t_read:
            frame = src.read()
        if frame is None:
            break
        size = (frame.shape[1], frame.shape[0])
        with Timer() as t_proc:
            out, extra = fn(frame)
        if show:
            fps = fps_meter.tick()
            draw_hud(out, [f"{name}  {size[0]}x{size[1]}", f"FPS {fps:5.1f}  {extra}",
                           f"frame {max(0, i - warmup)}/{frames}" + ("  (warmup)" if i < warmup else "")])
            cv2.imshow(WIN, out)
            cv2.waitKey(1)
        if i == warmup:
            t0 = time.perf_counter()        # таймер FPS стартує з першого виміряного кадру
        if i >= warmup:
            read.add(t_read.ms)
            proc.add(t_proc.ms)
            loop.add((time.perf_counter() - t_loop) * 1000)
    elapsed = time.perf_counter() - t0
    n = len(loop.values)
    return {
        "pipeline": name, "size": f"{size[0]}x{size[1]}", "frames": n,
        "fps": (n - 1) / elapsed if n > 1 else 0.0,
        "read_p50": read.p50, "read_p95": read.p95,
        "proc_p50": proc.p50, "proc_p95": proc.p95,
        "loop_p50": loop.p50, "loop_p95": loop.p95,
    }


def make_pipelines(no_yolo: bool):
    def passthrough(f):
        return f, ""

    pipes = [("read only", passthrough, False), ("camera -> screen", passthrough, True)]
    if no_yolo:
        return pipes

    from ultralytics import YOLO
    devices = ["cpu"] + ([d] if (d := gpu_device()) else [])
    for dev in devices:
        model = YOLO(str(ROOT / "yolo26n.pt"))

        def yolo(f, model=model, dev=dev):
            r = model.predict(f, imgsz=640, device=dev, verbose=False)[0]
            return r.plot(), f"objects: {len(r.boxes)}"

        pipes.append((f"YOLO26n {dev}", yolo, True))
    return pipes


def save_chart(rows: list[dict], path: Path, title_suffix: str):
    """Згруповані стовпці: FPS для кожного конвеєра і роздільної здатності."""
    sizes = list(dict.fromkeys(r["requested"] for r in rows))
    pipes = list(dict.fromkeys(r["pipeline"] for r in rows))
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]      # категоріальні слоти 1–4, фіксований порядок
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(sizes))
    bw = 0.8 / len(pipes)
    for i, p in enumerate(pipes):
        vals = [next(r["fps"] for r in rows if r["pipeline"] == p and r["requested"] == s) for s in sizes]
        bars = ax.bar(x + (i - (len(pipes) - 1) / 2) * bw, vals, bw - 0.02, label=p, color=colors[i % 4])
        ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2, color="#333333")
    ax.axhline(30, ls="--", lw=1, c="#9c9c9c")
    ax.text(x[-1] + 0.45, 32.4, "camera limit 30 FPS", color="#6b6b6b", ha="right", fontsize=8)
    ax.set_xticks(x, sizes)
    ax.set_ylabel("FPS (frames per second)")
    ax.set_ylim(0, 36)
    ax.set_title(f"Webcam pipeline throughput by resolution{title_suffix}", fontsize=11)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncols=len(pipes), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--resolutions", default="640x480,1280x720,1920x1080")
    ap.add_argument("--frames", type=int, default=150, help="кадрів на вимір")
    ap.add_argument("--warmup", type=int, default=30, help="кадрів прогріву (камера, модель, GPU)")
    ap.add_argument("--no-yolo", action="store_true")
    args = ap.parse_args()

    pipes = make_pipelines(args.no_yolo)
    rows = []
    hdr = (f"{'запит':<11}{'фактично':<11}{'конвеєр':<18}{'FPS':>6}{'read p50':>10}"
           f"{'proc p50':>10}{'loop p95':>10}")
    print(hdr + "\n" + "-" * len(hdr))
    for res in args.resolutions.split(","):
        w, h = map(int, res.lower().split("x"))
        with VideoSource(args.source, w, h) as src:
            for name, fn, show in pipes:
                r = run_pipeline(src, name, fn, args.frames, args.warmup, show)
                r["requested"] = res
                rows.append(r)
                print(f"{res:<11}{r['size']:<11}{name:<18}{r['fps']:>6.1f}{r['read_p50']:>10.1f}"
                      f"{r['proc_p50']:>10.1f}{r['loop_p95']:>10.1f}")
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    machine = f"{platform.system()} {platform.machine()}, {platform.processor() or ''}".strip(", ")
    try:
        import subprocess
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        machine = cpu or machine
    except OSError:
        pass

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "camera_benchmark.json").write_text(json.dumps({"machine": machine, "rows": rows}, indent=2))
    lines = [f"Машина: {machine}; {args.frames} кадрів на вимір після {args.warmup} кадрів прогріву.", "",
             "| Запит | Фактично | Конвеєр | FPS | read p50, ms | process p50, ms | process p95, ms | loop p95, ms |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['requested']} | {r['size']} | {r['pipeline']} | {r['fps']:.1f} | {r['read_p50']:.1f} "
                     f"| {r['proc_p50']:.1f} | {r['proc_p95']:.1f} | {r['loop_p95']:.1f} |")
    (OUT / "camera_benchmark.md").write_text("\n".join(lines) + "\n")
    save_chart(rows, OUT / "camera_benchmark.png", f" ({machine})")
    print("\nЗвіт:", OUT / "camera_benchmark.md")
    print("Графік:", OUT / "camera_benchmark.png")


if __name__ == "__main__":
    main()
