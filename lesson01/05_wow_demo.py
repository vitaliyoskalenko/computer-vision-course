"""Заняття 1, демо 5. «Куди ми прийдемо»: детекція + трекінг + підрахунок людей у реальному часі.

Це прев'ю того, що студенти побудують самі до кінця курсу (заняття 10–12).

Запуск:
    python lesson01/05_wow_demo.py                         # data/vtest.avi
    python lesson01/05_wow_demo.py --source 0              # вебкамера
    python lesson01/05_wow_demo.py --save                  # записати результат у mp4

Клавіші:  q — вихід
"""

import argparse
from pathlib import Path

import cv2

from cvkit import FPSMeter, LatencyStats, Timer, VideoSink, VideoSource, draw_box, draw_hud

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "lesson01"


def color_for(track_id: int):
    """Стабільний колір для кожного ID трека."""
    return tuple(int(c) for c in ((track_id * 47) % 255, (track_id * 91) % 255, (track_id * 151) % 255))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(ROOT / "data" / "vtest.avi"))
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--no-show", action="store_true", help="без вікна (для запису/сервера)")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)

    src = VideoSource(args.source)
    print(src.info())
    sink = VideoSink(OUT / "wow_demo.mp4", fps=src.fps) if args.save else None
    fps_meter, lat = FPSMeter(), LatencyStats()
    seen_ids: set[int] = set()

    with src:
        for frame in src:
            with Timer() as t:
                # classes=[0] — лише «person»; persist=True — трекер пам'ятає об'єкти між кадрами
                res = model.track(frame, imgsz=args.imgsz, classes=[0], persist=True,
                                  tracker="bytetrack.yaml", verbose=False)[0]
            lat.add(t.ms)
            fps = fps_meter.tick()

            boxes = res.boxes
            if boxes.id is not None:
                for box, tid, conf in zip(boxes.xyxy.tolist(), boxes.id.int().tolist(), boxes.conf.tolist()):
                    seen_ids.add(tid)
                    draw_box(frame, box, f"#{tid} {conf:.2f}", color_for(tid))

            draw_hud(frame, [
                f"{args.model}  imgsz={args.imgsz}  CPU",
                f"FPS: {fps:5.1f}   latency p95: {lat.p95:5.1f} ms",
                f"people now: {len(boxes)}   unique: {len(seen_ids)}",
            ])

            if sink:
                sink.write(frame)
            if not args.no_show:
                cv2.imshow("Lesson 1 - where we are going", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if sink:
        sink.release()
        print("Відео збережено:", sink.path)
    cv2.destroyAllWindows()
    print("Latency:", lat.summary(), "| унікальних людей:", len(seen_ids))


if __name__ == "__main__":
    main()
