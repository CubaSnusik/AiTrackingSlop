"""Эффекты в рамке между пальцами.

Модули:
  config    — настройки и константы
  camera    — камеры: список, подбор режима, чтение в потоке
  hands     — распознавание рук, жесты, сглаживание
  geometry  — геометрия рамки
  effects   — эффекты (Blur, Liquid Glass, Prism, Warp, Negative, B&W, Neon, ASCII, Pixel)
  anime     — аниме-эффект (AnimeGAN на видеокарте + рисовка)
  overlay   — PNG-картинки на рамке
  engine    — главный цикл обработки (фоновый поток)
  gui       — интерфейс
"""

import os

# ускоряет открытие камеры через MSMF (иначе бывает задержка в несколько секунд);
# должно быть задано до первого импорта cv2
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402

cv2.setUseOptimized(True)
