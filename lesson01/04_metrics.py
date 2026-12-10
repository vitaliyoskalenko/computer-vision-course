"""Заняття 1, демо 4. Метрики детекції: IoU, TP/FP/FN, Precision, Recall і поріг впевненості.

Запуск:  python lesson01/04_metrics.py

Результат (output/lesson01/):
    iou_examples.png   — як виглядають IoU = 0.3 / 0.5 / 0.8
    toy_scene.png      — фото людей із розміткою та умовними передбаченнями
    pr_threshold.png   — як поріг confidence змінює Precision і Recall
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from cvkit import draw_box, iou, match_detections, precision_recall

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "lesson01"
OUT.mkdir(parents=True, exist_ok=True)

GREEN, BLUE, RED, ORANGE = (60, 180, 60), (220, 120, 30), (40, 40, 220), (0, 150, 255)


def make_people_scene(target_boxes):
    """Колаж із шести людей із кадру 40 відео курсу; рамки передбачень — умовні."""
    video_path = ROOT / "data" / "vtest.avi"
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError(f"Не вдалося прочитати кадр 40 із {video_path}")

    # Рамки людей у вихідному кадрі 768 x 576 (ручна розмітка для колажу).
    source_boxes = [(376, 178, 402, 256), (398, 184, 426, 263),
                    (438, 184, 460, 272), (567, 235, 605, 332),
                    (599, 232, 635, 326), (734, 280, 768, 395)]
    scene = np.full((400, 1000, 3), 245, np.uint8)
    for source, target in zip(source_boxes, target_boxes, strict=True):
        sx1, sy1, sx2, sy2 = source
        x1, y1, x2, y2 = target
        person = frame[sy1:sy2, sx1:sx2]
        scene[y1:y2, x1:x2] = cv2.resize(person, (x2 - x1, y2 - y1))
    cv2.putText(scene, "Photo collage from vtest.avi; predictions are simulated",
                (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 70, 70), 1, cv2.LINE_AA)
    return scene


# ---------------------------------------------------------------- 1. IoU на прикладах
def box_with_iou(base, target):
    """Зсуваємо копію base по горизонталі, поки IoU не стане ≈ target."""
    x1, y1, x2, y2 = base
    for dx in np.linspace(0, x2 - x1, 400):
        b = (x1 + dx, y1, x2 + dx, y2)
        if iou(base, b) <= target:
            return b
    return base


canvas = np.full((260, 900, 3), 255, np.uint8)
for i, target in enumerate([0.3, 0.5, 0.8]):
    gt = (40 + i * 300, 50, 190 + i * 300, 210)
    pr = box_with_iou(gt, target)
    draw_box(canvas, gt, "GT", GREEN)
    draw_box(canvas, pr, None, BLUE)
    cv2.putText(canvas, f"IoU = {iou(gt, pr):.2f}", (60 + i * 300, 245),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
cv2.imwrite(str(OUT / "iou_examples.png"), canvas)

# ---------------------------------------------------------------- 2. Навчальний колаж із фото людей
# Розмітка (ground truth): 6 людей
gt = [(40, 60, 140, 300), (180, 80, 270, 310), (320, 50, 420, 300),
      (470, 90, 560, 320), (610, 70, 700, 310), (740, 100, 820, 320)]
# Умовні передбачення моделі: бокс + впевненість (нейромережа тут не запускається)
pred = [
    ((45, 65, 138, 295), 0.95),    # точне попадання
    ((185, 85, 268, 315), 0.91),   # точне попадання
    ((330, 55, 425, 305), 0.88),   # точне попадання
    ((500, 150, 600, 360), 0.62),  # неточна локалізація: IoU < 0.5 → FP + FN
    ((612, 72, 702, 305), 0.83),   # точне попадання
    ((615, 80, 705, 315), 0.55),   # дублікат того ж об'єкта → FP
    ((880, 40, 960, 200), 0.41),   # хибна тривога (нема об'єкта) → FP
    # людина №6 (740..820) пропущена моделлю → FN
]
boxes = [b for b, _ in pred]
scores = [s for _, s in pred]
m = match_detections(gt, boxes, scores, iou_thr=0.5)
p, r, f1 = precision_recall(m.tp, m.fp, m.fn)
print(f"IoU>=0.5:  TP={m.tp}  FP={m.fp}  FN={m.fn}")
print(f"Precision={p:.2f}  Recall={r:.2f}  F1={f1:.2f}")

scene = make_people_scene(gt)
matched_gt = {gi for _, gi, _ in m.pairs}
matched_pr = {pi: v for pi, _, v in m.pairs}
for gi, g in enumerate(gt):
    draw_box(scene, g, "GT" if gi in matched_gt else "GT (FN)", GREEN if gi in matched_gt else ORANGE, 2)
for pi, (b, s) in enumerate(pred):
    if pi in matched_pr:
        # підпис TP — всередині боксу знизу
        draw_box(scene, b, None, BLUE, 2)
        cv2.putText(scene, f"TP {s:.2f}", (int(b[0]) + 5, int(b[3]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLUE, 1, cv2.LINE_AA)
    else:
        # підпис FP — під боксом, з IoU до найближчого GT (якщо бокс поруч з об'єктом)
        draw_box(scene, b, None, RED, 2)
        best = max(iou(b, g) for g in gt)
        text = f"FP {s:.2f}" + (f" IoU {best:.2f}" if best > 0.1 else "")
        cv2.putText(scene, text, (int(b[0]), int(b[3]) + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1, cv2.LINE_AA)
cv2.putText(scene, f"TP={m.tp} FP={m.fp} FN={m.fn}   Precision={p:.2f}  Recall={r:.2f}",
            (20, 385), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
cv2.imwrite(str(OUT / "toy_scene.png"), scene)

# ---------------------------------------------------------------- 3. Поріг впевненості
# Синтетичний «датасет»: 300 кадрів, на кожному 0..6 об'єктів
rng = np.random.default_rng(42)
frames = []
for _ in range(300):
    g_list, p_list = [], []
    for _ in range(rng.integers(0, 7)):
        x, y = rng.uniform(0, 900), rng.uniform(0, 500)
        g = (x, y, x + 80, y + 200)
        g_list.append(g)
        if rng.random() < 0.9:                    # модель «бачить» 90% об'єктів
            j = rng.normal(0, 8, 4)
            p_list.append(((g[0] + j[0], g[1] + j[1], g[2] + j[2], g[3] + j[3]),
                           float(np.clip(rng.beta(5, 2), 0, 1))))
    for _ in range(rng.poisson(1.5)):             # хибні тривоги з низькою впевненістю
        x, y = rng.uniform(0, 900), rng.uniform(0, 500)
        p_list.append(((x, y, x + 80, y + 200), float(np.clip(rng.beta(2, 4), 0, 1))))
    frames.append((g_list, p_list))

thresholds = np.linspace(0.05, 0.95, 37)
P, R = [], []
for t in thresholds:
    TP = FP = FN = 0
    for g_list, p_list in frames:
        kept = [(b, s) for b, s in p_list if s >= t]
        mm = match_detections(g_list, [b for b, _ in kept], [s for _, s in kept])
        TP, FP, FN = TP + mm.tp, FP + mm.fp, FN + mm.fn
    pp, rr, _ = precision_recall(TP, FP, FN)
    P.append(pp)
    R.append(rr)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(thresholds, P, label="Precision", lw=2)
ax[0].plot(thresholds, R, label="Recall", lw=2)
ax[0].set_xlabel("confidence threshold")
ax[0].set_title("Threshold is a business decision")
ax[0].axvspan(0.1, 0.3, color="tab:orange", alpha=0.12)
ax[0].text(0.2, 0.06, "security:\ndo not miss", ha="center", fontsize=9)
ax[0].axvspan(0.7, 0.9, color="tab:green", alpha=0.12)
ax[0].text(0.8, 0.06, "fines:\ndo not be wrong", ha="center", fontsize=9)
ax[0].set_ylim(0, 1.02)
ax[0].legend()
ax[1].plot(R, P, lw=2, c="tab:purple")
ax[1].set_xlabel("Recall")
ax[1].set_ylabel("Precision")
ax[1].set_title("Precision–Recall curve")
ax[1].set_xlim(0, 1.02)
ax[1].set_ylim(0, 1.02)
for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "pr_threshold.png", dpi=150)
print("Збережено графіки в", OUT)

cv2.imshow("IoU examples", canvas)
cv2.imshow("Toy scene: GT vs predictions", scene)
cv2.waitKey(0)
cv2.destroyAllWindows()
plt.show()
