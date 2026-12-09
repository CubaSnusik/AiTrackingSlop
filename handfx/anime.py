"""Аниме-эффект: AnimeGAN на видеокарте в отдельном потоке + рисовка."""

import math
import os
import threading
import time
import urllib.request
import cv2
import numpy as np

from .config import ANIME_MAX_AGE, ANIME_STYLES, MODELS_DIR


class AnimeStylizer(threading.Thread):
    """Отдельный поток с нейросетью AnimeGANv2 на видеокарте (CUDA).

    Главный цикл кладёт сюда кусок кадра вокруг рамки (submit), поток его
    перерисовывает в аниме-стиле и выдаёт результат вместе с координатами,
    откуда этот кусок взят. Видео при этом не ждёт нейросеть.
    """

    def __init__(self):
        super().__init__(daemon=True)
        self.cond = threading.Condition()
        self.job = None            # (crop BGR, (x0, y0, x1, y1), style)
        self.result = None         # (img BGR, (x0, y0, x1, y1), time)
        self.sessions = {}
        self.ms = 0.0
        self.device = ""
        self.status = ""
        self.stop = False
        self.start()

    def submit(self, crop, box, style, toon=True):
        with self.cond:
            self.job = (crop, box, style, toon)
            self.cond.notify()

    def get(self):
        r = self.result
        if r is None or time.time() - r[2] > ANIME_MAX_AGE:
            return None
        return r

    def _session(self, style):
        if style in self.sessions:
            return self.sessions[style]
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        try:
            ort.preload_dlls()       # подхватить CUDA/cuDNN из pip-пакетов nvidia-*
        except Exception:
            pass
        fname, url, _layout, _px = ANIME_STYLES[style]
        path = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(path):
            self.status = f"Скачиваю модель {style}…"
            os.makedirs(MODELS_DIR, exist_ok=True)
            urllib.request.urlretrieve(url + fname, path + ".part")
            os.replace(path + ".part", path)
        self.status = f"Загружаю {style}…"
        s = ort.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.device = "GPU" if s.get_providers()[0] == "CUDAExecutionProvider" else "CPU"
        self.sessions[style] = s
        self.status = ""
        return s

    def run(self):
        while not self.stop:
            with self.cond:
                self.cond.wait_for(lambda: self.job is not None or self.stop, 0.5)
                job, self.job = self.job, None
            if job is None:
                continue
            crop, box, style, toon = job
            try:
                sess = self._session(style)
            except Exception as e:
                self.status = f"Аниме: ошибка ({e})"
                time.sleep(1)
                continue
            _f, _u, layout, max_px = ANIME_STYLES[style]
            t0 = time.time()
            h, w = crop.shape[:2]
            # уменьшаем до предела пикселей; стороны кратны 8 (так нужно сети),
            # v3 требует минимум 256 по каждой стороне
            s = min(1.0, math.sqrt(max_px / (w * h)))
            low = 256 if layout == "nhwc" else 8
            nw, nh = max(low, int(w * s) // 8 * 8), max(low, int(h * s) // 8 * 8)
            x = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) * (1 / 127.5) - 1
            x = x[None] if layout == "nhwc" else x.transpose(2, 0, 1)[None]
            y = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
            if layout == "nchw":
                y = y.transpose(1, 2, 0)
            y = ((y + 1) * 127.5).clip(0, 255).astype(np.uint8)
            y = cv2.cvtColor(y, cv2.COLOR_RGB2BGR)
            if toon:
                y = toon_colors(y)       # заливки/тени считаем в малом разрешении — быстро
            y = cv2.resize(y, (w, h), interpolation=cv2.INTER_CUBIC)
            if toon:
                y = toon_lines(y, crop)  # контуры — в полном, чтобы были чёткими
            self.ms = 0.8 * self.ms + 0.2 * (time.time() - t0) * 1000
            self.result = (y, box, t0)


def toon_colors(img):
    """Cel-shading: ровные заливки, ступенчатые тени, сочные цвета."""
    sm = cv2.bilateralFilter(img, 7, 60, 7)
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].astype(np.float32)
    step = 255 / 6
    Lq = (np.floor(L / step) + 0.5) * step          # тени "ступеньками", как в аниме
    lab[..., 0] = np.clip(Lq * 0.65 + L * 0.35, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=1.4)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def toon_lines(img, src):
    """Тёмные контуры по исходному кадру (Canny на половинном размере — меньше шума)."""
    h, w = img.shape[:2]
    g = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
    g = cv2.bilateralFilter(g, 7, 40, 7)
    e = cv2.Canny(g, 40, 100)
    e = cv2.resize(e, (w, h), interpolation=cv2.INTER_LINEAR)
    e = cv2.GaussianBlur(e, (3, 3), 0)
    inv = 255 - cv2.convertScaleAbs(e, alpha=0.9)
    return cv2.multiply(img, cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR), scale=1 / 255)


def anime_box(poly, fw, fh, margin=0.15):
    """Область кадра вокруг фигуры (с запасом), которую отдаём нейросети."""
    x, y, bw, bh = cv2.boundingRect(poly)
    mx, my = int(bw * margin) + 8, int(bh * margin) + 8
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(fw, x + bw + mx), min(fh, y + bh + my)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return x0, y0, x1, y1


def draw_anime(frame, poly, result, k):
    """Наложить последний аниме-результат на фигуру. Пиксели берутся с тех же
    мест сцены, откуда были взяты, — поэтому при движении рамки ничего не съезжает."""
    img, (x0, y0, x1, y1), _t = result
    fh, fw = frame.shape[:2]
    x1, y1 = min(x1, fw), min(y1, fh)
    roi = frame[y0:y1, x0:x1]
    img = img[:y1 - y0, :x1 - x0]
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly - np.int32([x0, y0])], 255)
    if k < 0.99:  # сила < 1 — смешиваем с оригиналом
        img = cv2.addWeighted(img, k, roi, 1 - k, 0)
    cv2.copyTo(img, mask, roi)
