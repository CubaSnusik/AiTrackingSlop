"""Распознавание рук (MediaPipe), жесты и сглаживание точек."""

import math
import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .config import (
    DETECT_W,
    EURO_BETA,
    EURO_MIN_CUTOFF,
    FINGERS,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_TIP,
    MODEL_PATH,
    MODEL_URL,
    THUMB_TIP,
    WRIST,
)


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Скачиваю модель рук...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


class HandTracker:
    """Синхронная детекция: результат всегда относится к тому же кадру, что и на экране."""

    def __init__(self):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_ts = -1
        self.ms = 0.0

    def detect(self, frame_bgr):
        """Список рук (массивы 21x2 в пикселях), отсортированных слева направо."""
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (DETECT_W, int(h * DETECT_W / w)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        ts = int(time.monotonic() * 1000)
        if ts <= self.last_ts:
            ts = self.last_ts + 1
        self.last_ts = ts

        t = time.perf_counter()
        res = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        self.ms = 0.9 * self.ms + 0.1 * (time.perf_counter() - t) * 1000

        hands = [np.array([[p.x * w, p.y * h] for p in lm]) for lm in res.hand_landmarks]
        hands.sort(key=lambda lm: lm[WRIST][0])  # стабильный порядок: левая на экране — первая
        return hands

    def close(self):
        self.landmarker.close()


def hand_size(lm):
    return np.linalg.norm(lm[MIDDLE_MCP] - lm[WRIST]) + 1e-6


def is_fist(lm):
    """Кулак: все 4 пальца согнуты (кончик ближе к запястью, чем средний сустав)."""
    w = lm[WRIST]
    return all(np.linalg.norm(lm[tip] - w) < np.linalg.norm(lm[pip] - w) for tip, pip in FINGERS)


def tri_area(lm):
    """Площадь треугольника большой–указательный–средний: насколько раскрыты пальцы."""
    a, b, c = lm[THUMB_TIP], lm[INDEX_TIP], lm[MIDDLE_TIP]
    u, v = b - a, c - a
    return abs(u[0] * v[1] - u[1] * v[0]) / 2


def pinch_spread3(lm):
    """Насколько 3 пальца одной руки (большой, указательный, средний) далеко
    от общей точки, в долях размера ладони."""
    pts = np.array([lm[THUMB_TIP], lm[INDEX_TIP], lm[MIDDLE_TIP]])
    return np.linalg.norm(pts - pts.mean(axis=0), axis=1).max() / hand_size(lm)


def pinch_spread(hands):
    """Насколько 4 пальца (большие + указательные обеих рук) далеко от общей точки,
    в долях размера ладони."""
    pts = np.array([hands[0][THUMB_TIP], hands[0][INDEX_TIP], hands[1][THUMB_TIP], hands[1][INDEX_TIP]])
    spread = np.linalg.norm(pts - pts.mean(axis=0), axis=1).max()
    return spread / ((hand_size(hands[0]) + hand_size(hands[1])) / 2)


class OneEuro:
    """One Euro filter для 2D-точки."""

    def __init__(self, min_cutoff=EURO_MIN_CUTOFF, beta=EURO_BETA, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = None
        self.t = 0.0

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.dx)
        a = self._alpha(dt, cutoff)
        self.x = a * x + (1 - a) * self.x
        return self.x
