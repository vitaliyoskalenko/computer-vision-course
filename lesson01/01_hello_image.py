"""Заняття 1, демо 1. Зображення в OpenCV — це просто масив NumPy.

Запуск:  python lesson01/01_hello_image.py
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "lesson01"
OUT.mkdir(parents=True, exist_ok=True)

# 1. Читання зображення
img = cv2.imread(str(ROOT / "data" / "fruits.jpg"))
if img is None:
    raise FileNotFoundError("Не знайдено data/fruits.jpg")

# 2. Що таке зображення для комп'ютера
print("type :", type(img))            # numpy.ndarray
print("shape:", img.shape)            # (висота, ширина, канали) = (H, W, C)
print("dtype:", img.dtype)            # uint8: значення 0..255
print("pixel [100, 200] (B, G, R):", img[100, 200])

# 3. Пастка №1: OpenCV зберігає канали як BGR, matplotlib очікує RGB
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(img);              ax[0].set_title("BGR shown as RGB (wrong colors)")
ax[1].imshow(rgb);              ax[1].set_title("After cvtColor BGR→RGB")
ax[2].imshow(gray, cmap="gray"); ax[2].set_title(f"Grayscale, shape={gray.shape}")
for a in ax:
    a.axis("off")
plt.tight_layout()
plt.savefig(OUT / "bgr_vs_rgb.png", dpi=150)
print("Збережено:", OUT / "bgr_vs_rgb.png")

# 4. Кроп — це зріз масиву (без копіювання!)
h, w = img.shape[:2]
crop = img[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
crop_copy = crop.copy()               # без .copy() зміни crop змінять і img
cv2.imwrite(str(OUT / "crop.jpg"), crop_copy)

# 5. Показ у вікні OpenCV
cv2.imshow("OpenCV window (any key to close)", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
plt.show()
