"""
Эффект-окно между пальцами.

Две руки: углы — большой и указательный палец каждой руки.
  rect  — ровный прямоугольник, охватывающий 4 пальца (размер + поворот)
  free  — фигура точно по пальцам: если перевернуть одну руку,
          фигура перехлёстывается сама через себя ("бантик")
Одна рука: прямоугольник 16:9 по диагонали большой–указательный.

Жесты:
  4 пальца (оба больших + оба указательных) свести в одну точку — вкл/выкл
  Сжать кулак, когда эффект выключен — следующий эффект

Эффекты: Blur, Liquid Glass, Prism, Warp, Negative, B&W,
         Anime — нейросеть AnimeGANv2 на видеокарте (CUDA) перерисовывает то,
         что в рамке, в аниме-стиле (Hayao / Shinkai / Paprika),
         Image — PNG (с прозрачностью) натягивается на фигуру: тянется, крутится,
         наклоняется в перспективе, а в "бантике" перекручивается как лента
Всё управление — в панели справа; клавиши дублируют её:
  Q / Esc  — выход
  Space    — вкл/выкл
  E        — следующий эффект
  + / -    — сила эффекта
  M        — режим rect / free
  C        — белый контур вкл/выкл
  H        — точки рук вкл/выкл
"""

import math
import os
import threading
import time
import urllib.request

# ускоряет открытие камеры через MSMF (иначе бывает задержка в несколько секунд)
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

CAM_W, CAM_H, CAM_FPS = 1280, 720, 30
DETECT_W = 480         # ширина кадра для нейросети (меньше — быстрее)

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (кончик, средний сустав)

# Сглаживание One Euro: при медленном движении убирает дрожание,
# при быстром почти не добавляет задержки.
EURO_MIN_CUTOFF = 2.0  # меньше — меньше дрожания в покое
EURO_BETA = 0.015      # больше — меньше задержки при быстрых движениях
HOLD_TIME = 0.25       # сек держать фигуру, если руки пропали

PINCH_ON = 0.45        # 4 пальца "вместе", если разброс < 0.45 размера ладони
PINCH_OFF = 0.9        # жест отпущен, когда разброс > 0.9 размера ладони
GESTURE_COOLDOWN = 0.6 # сек между срабатываниями жестов

EFFECTS = ["Blur", "Liquid Glass", "Prism", "Warp", "Negative", "B&W", "Anime", "Image"]
ANIME_EFFECT = EFFECTS.index("Anime")   # нейросеть AnimeGANv2 на видеокарте
IMAGE_EFFECT = EFFECTS.index("Image")   # не фильтр, а наложение картинки (PNG) на фигуру
IMAGE_MAX_SIDE = 1280                   # большие картинки уменьшаем при загрузке

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_V2_URL = "https://storage.googleapis.com/ailia-models/animeganv2/"
_V3_URL = "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/"
# название → (файл, откуда скачать, раскладка входа, предел пикселей для сети)
# v3 быстрее (~20 мс) и рисует "анимешнее", поэтому ей можно дать больше пикселей
ANIME_STYLES = {
    "Hayao v3": ("AnimeGANv3_Hayao_36.onnx", _V3_URL, "nhwc", 288 * 512),
    "Shinkai v3": ("AnimeGANv3_Shinkai_37.onnx", _V3_URL, "nhwc", 288 * 512),
    "Paprika": ("generator_Paprika.onnx", _V2_URL, "nchw", 256 * 448),
    "Hayao v2": ("generator_Hayao.onnx", _V2_URL, "nchw", 256 * 448),
    "Shinkai v2": ("generator_Shinkai.onnx", _V2_URL, "nchw", 256 * 448),
}
ANIME_MAX_AGE = 0.5            # сек: более старый результат не показываем (сцена могла смениться)
MAP_SCALE = 0.5        # карты искажений считаются в половинном разрешении (быстрее)

cv2.setUseOptimized(True)


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Скачиваю модель рук...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


# ---------------------------------------------------------------- камера

def open_cam(index, backend, w, h):
    # MJPG — без него многие веб-камеры в 720p дают 5–10 FPS.
    # Формат и размер передаём сразу при открытии: через cap.set() после открытия
    # DirectShow их часто игнорирует (c922 так и оставалась в YUY2 на 10 FPS).
    params = [cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"),
              cv2.CAP_PROP_FRAME_WIDTH, w,
              cv2.CAP_PROP_FRAME_HEIGHT, h]
    try:
        cap = cv2.VideoCapture(index, backend, params)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                return None
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        # CAP_PROP_FPS после открытия с параметрами НЕ ставим: в DirectShow это
        # сбрасывает камеру обратно на 640x480
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    except cv2.error as e:
        print(f"  не удалось открыть камеру {index}: {e}")
        return None


def measure_fps(cap, frames=20):
    try:
        for _ in range(5):          # прогрев
            if not cap.read()[0]:
                return 0.0
        t = time.perf_counter()
        for _ in range(frames):
            if not cap.read()[0]:
                return 0.0
        return frames / (time.perf_counter() - t)
    except cv2.error:              # некоторые драйверы падают внутри OpenCV
        return 0.0


def list_cameras():
    """Названия камер в порядке DirectShow (совпадает с индексами OpenCV CAP_DSHOW)."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        names = FilterGraph().get_input_devices()
        if names:
            return names
    except Exception:
        pass
    # запасной вариант без названий: пробуем открыть первые индексы
    names = []
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            names.append(f"Камера {i}")
        cap.release()
    return names


def pick_camera(index=0):
    """Перебираем режимы камеры и берём первый, который реально даёт ~30 FPS.

    Каждый режим открываем, замеряем и сразу закрываем: одна и та же камера,
    открытая дважды одновременно, у многих моделей (например, c922) ломается.
    """
    configs = [
        (cv2.CAP_DSHOW, CAM_W, CAM_H, "DSHOW"),
        (cv2.CAP_DSHOW, 640, 480, "DSHOW"),
    ]
    # MSMF — только если DirectShow вообще не открыл камеру: он может открываться
    # десятки секунд, а порядок камер у него может не совпадать со списком.
    msmf = [
        (cv2.CAP_MSMF, CAM_W, CAM_H, "MSMF"),
        (cv2.CAP_MSMF, 640, 480, "MSMF"),
    ]
    best = None  # (fps, backend, w, h, desc)
    for group in (configs, msmf):
        if best is not None:
            break
        for backend, w, h, name in group:
            cap = open_cam(index, backend, w, h)
            if cap is None:
                continue
            fps = measure_fps(cap)
            rw, rh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            desc = f"{name} {rw}x{rh}"
            print(f"  камера {index} {desc}: {fps:.1f} FPS")
            if fps > 0 and (best is None or fps > best[0] + 2):
                best = (fps, backend, w, h, desc)
            if fps >= 27:
                break
    if best is None:
        return None, ""

    fps, backend, w, h, desc = best
    cap = open_cam(index, backend, w, h)
    if cap is None:
        return None, ""
    print(f"Выбрано: {desc} ({fps:.1f} FPS)")
    if fps < 25:
        print("Камера сама отдаёт мало кадров — добавь света (в темноте камеры снижают FPS).")
    return cap, desc


class Camera:
    """Чтение камеры в отдельном потоке — всегда берём самый свежий кадр."""

    def __init__(self, index=0):
        cap, self.desc = pick_camera(index)
        self.running = cap is not None
        if cap is None:
            return
        self.cap = cap
        self.frame = None
        self.frame_id = 0
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                self.running = False
                break
            with self.cond:
                self.frame = f
                self.frame_id += 1
                self.cond.notify_all()
        with self.cond:
            self.cond.notify_all()

    def read_new(self, last_id, timeout=1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.frame_id != last_id or not self.running, timeout)
            return self.frame, self.frame_id

    def release(self):
        if not hasattr(self, "cap"):
            return
        self.running = False
        self.thread.join(timeout=1.0)  # дождаться, пока поток выйдет из cap.read()
        self.cap.release()


# ---------------------------------------------------------------- руки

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


# ---------------------------------------------------------------- эффекты
# Каждый эффект получает кусок кадра (roi), маску фигуры в нём, центр фигуры,
# время и силу (1 = по умолчанию), и возвращает обработанный кусок того же размера.

def blur_img(img, sigma):
    """Быстрый сильный блюр: уменьшаем в 4 раза, размываем, увеличиваем обратно."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def half_grid(w, h):
    """Сетка координат в половинном разрешении (значения — в пикселях полного размера)."""
    ws, hs = max(2, int(w * MAP_SCALE)), max(2, int(h * MAP_SCALE))
    xs = np.linspace(0, w - 1, ws, dtype=np.float32)
    ys = np.linspace(0, h - 1, hs, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    return X, Y


def upscale(a, w, h):
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)


def remap(img, mx, my):
    h, w = img.shape[:2]
    return cv2.remap(img, upscale(mx, w, h), upscale(my, w, h),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def fx_blur(roi, mask, c, t, k):
    return blur_img(roi, 8 * k)


def fx_liquid_glass(roi, mask, c, t, k):
    """Стекло: лёгкое матирование, преломление у краёв, блик по контуру."""
    h, w = roi.shape[:2]
    ms = cv2.resize(mask, (max(2, int(w * MAP_SCALE)), max(2, int(h * MAP_SCALE))),
                    interpolation=cv2.INTER_AREA)
    d = cv2.distanceTransform((ms > 127).astype(np.uint8), cv2.DIST_L2, 3) / MAP_SCALE
    d = cv2.GaussianBlur(d, (0, 0), 2)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    n = np.sqrt(gx * gx + gy * gy) + 1e-6
    nx, ny = gx / n, gy / n                       # нормаль внутрь фигуры

    edge = 45.0
    e = np.clip(1 - d / edge, 0, 1) ** 2          # 1 у края, 0 в глубине
    amp = 35.0 * k
    X, Y = half_grid(w, h)
    # у края берём пиксели "снаружи" и чуть увеличиваем середину — как толстая линза
    mx = X - nx * e * amp + (X - c[0]) * -0.06
    my = Y - ny * e * amp + (Y - c[1]) * -0.06

    src = cv2.blur(roi, (3, 3)) if k <= 1.2 else cv2.GaussianBlur(roi, (0, 0), 1.5 * k)
    out = remap(src, mx, my)
    out = cv2.convertScaleAbs(out, alpha=0.92, beta=22)   # чуть светлее, "матовое стекло"

    # блик: светлая кромка, ярче сверху-слева, и лёгкая тень у края снизу-справа
    # (всё в половинном разрешении, потом одно увеличение)
    dirl = nx * 0.6 + ny * 0.8                     # нормаль внутрь → кромка сверху-слева
    rim = np.exp(-d / 4.0) * np.clip(0.35 + 0.65 * dirl, 0, 1) * 170
    shade = np.clip(-dirl, 0, 1) * np.exp(-d / 12.0) * 35
    rim = cv2.cvtColor(upscale(rim.astype(np.uint8), w, h), cv2.COLOR_GRAY2BGR)
    shade = cv2.cvtColor(upscale(shade.astype(np.uint8), w, h), cv2.COLOR_GRAY2BGR)
    return cv2.subtract(cv2.add(out, rim), shade)


def fx_prism(roi, mask, c, t, k):
    """Призма: каналы R/G/B разъезжаются от центра + радужный отлив."""
    h, w = roi.shape[:2]
    X, Y = half_grid(w, h)
    dx, dy = X - c[0], Y - c[1]
    s = 0.035 * k
    b = remap(roi[..., 0], c[0] + dx * (1 - s), c[1] + dy * (1 - s))
    g = remap(roi[..., 1], X, Y)
    r = remap(roi[..., 2], c[0] + dx * (1 + s), c[1] + dy * (1 + s))
    out = cv2.merge([b, g, r])

    ang = np.arctan2(dy, dx)
    hue = ((ang / (2 * np.pi) + 0.5) * 180 + t * 40 + np.hypot(dx, dy) * 0.25) % 180
    hsv = cv2.merge([hue.astype(np.uint8),
                     np.full(hue.shape, 200, np.uint8),
                     np.full(hue.shape, 255, np.uint8)])
    rainbow = upscale(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), w, h)
    return cv2.addWeighted(out, 0.82, rainbow, 0.18, 0)


def fx_warp(roi, mask, c, t, k):
    """Воронка + волны, анимированные во времени."""
    h, w = roi.shape[:2]
    X, Y = half_grid(w, h)
    dx, dy = X - c[0], Y - c[1]
    r = np.sqrt(dx * dx + dy * dy)
    R = max(r[cv2.resize(mask, (X.shape[1], X.shape[0])) > 127].max(initial=1.0), 1.0)
    f = np.clip(1 - r / R, 0, 1)
    theta = k * (2.2 * f * f * math.sin(t * 1.3) + 0.12 * np.sin(r / 14.0 - t * 5.0) * f)
    cs, sn = np.cos(theta), np.sin(theta)
    mx = c[0] + dx * cs - dy * sn
    my = c[1] + dx * sn + dy * cs
    return remap(roi, mx, my)


def fx_negative(roi, mask, c, t, k):
    return cv2.bitwise_not(roi)


def fx_grayscale(roi, mask, c, t, k):
    """Чёрно-белый; сила > 1 добавляет контраст."""
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if abs(k - 1.0) > 0.05:
        g = cv2.convertScaleAbs(g, alpha=k, beta=128 * (1 - k))
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


EFFECT_FUNCS = [fx_blur, fx_liquid_glass, fx_prism, fx_warp, fx_negative, fx_grayscale]


def apply_effect(frame, poly, effect_idx, strength, t):
    h, w = frame.shape[:2]
    x, y, bw, bh = cv2.boundingRect(poly)
    pad = 40  # запас, чтобы искажения брали реальные пиксели из-за края фигуры
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    if x1 - x0 <= 8 or y1 - y0 <= 8 or bw < 3 or bh < 3:
        return
    roi = frame[y0:y1, x0:x1]
    mask = np.zeros(roi.shape[:2], np.uint8)
    local = poly - (x0, y0)
    # fillPoly заливает и самопересекающуюся фигуру (обе половинки "бантика")
    cv2.fillPoly(mask, [local], 255)
    c = local.mean(axis=0).astype(np.float32)
    out = EFFECT_FUNCS[effect_idx](roi, mask, c, t, strength)
    cv2.copyTo(out, mask, roi)  # пишет прямо в frame


def rect_from_diagonal(a, b, aspect=16 / 9):
    """Прямоугольник с соотношением сторон aspect, у которого a и b — противоположные углы."""
    c = (a + b) / 2
    d = b - a
    length = np.linalg.norm(d)
    if length < 1:
        return None
    ang = np.degrees(np.arctan2(d[1], d[0]))
    w = length * aspect / np.hypot(aspect, 1)
    h = length / np.hypot(aspect, 1)
    tilt = np.degrees(np.arctan2(1, aspect))
    return cv2.boxPoints(((c[0], c[1]), (w, h), ang - tilt))


# ---------------------------------------------------------------- картинки (PNG)

def load_image(path):
    """PNG/JPG/WebP → BGRA uint8. Через imdecode, чтобы работали пути с кириллицей."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("не удалось прочитать картинку")
    if img.dtype != np.uint8:
        img = (img / 257).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    h, w = img.shape[:2]
    s = IMAGE_MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return img


# все способы обойти 4 угла по кругу (4 поворота × 2 направления)
_CYCLES = [np.roll(np.arange(4), -s) for s in range(4)] + \
          [np.roll(np.arange(4)[::-1], -s) for s in range(4)]


def orient_corners(poly, anchors):
    """Переставить углы прямоугольника poly так, чтобы они шли как anchors
    (верх-лево, верх-право, низ-право, низ-лево картинки). Без этого картинка
    прыгала бы на 90° — boxPoints отдаёт углы в произвольном порядке."""
    best = min(_CYCLES, key=lambda p: np.linalg.norm(poly[p] - anchors, axis=1).sum())
    return poly[best]


def seg_intersection(a, b, c, d):
    """Точка пересечения отрезков ab и cd или None."""
    r, s = b - a, d - c
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-6:
        return None
    t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den
    u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / den
    if 0 <= t <= 1 and 0 <= u <= 1:
        return (a + t * r).astype(np.float32)
    return None


def draw_image(frame, img, corners):
    """Натянуть BGRA-картинку на 4 угла (TL, TR, BR, BL) с учётом прозрачности."""
    fh, fw = frame.shape[:2]
    dst = corners.astype(np.float32)
    x, y, bw, bh = cv2.boundingRect(dst.astype(np.int32))
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + bw), min(fh, y + bh)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return
    ih, iw = img.shape[:2]
    src = np.float32([[0, 0], [iw - 1, 0], [iw - 1, ih - 1], [0, ih - 1]])
    local = (dst - np.float32([x0, y0])).astype(np.float32)
    size = (x1 - x0, y1 - y0)

    if cv2.isContourConvex(local.astype(np.int32)):
        # обычная фигура — перспектива: тянется, крутится, наклоняется
        M = cv2.getPerspectiveTransform(src, local)
        warped = cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    else:
        warped = np.zeros((size[1], size[0], 4), np.uint8)
        P = local
        C = np.float32([(iw - 1) / 2, (ih - 1) / 2])   # центр картинки
        X12_30 = seg_intersection(P[1], P[2], P[3], P[0])
        X01_23 = seg_intersection(P[0], P[1], P[2], P[3])
        if X12_30 is not None:
            # "бантик" с лепестками сверху и снизу: картинка перекручивается как лента —
            # верхняя половина в одном лепестке, нижняя (зеркально) в другом
            pairs = [((0, 1), X12_30, (0, 1)), ((2, 3), X12_30, (2, 3))]
        elif X01_23 is not None:
            # лепестки слева и справа
            pairs = [((1, 2), X01_23, (1, 2)), ((3, 0), X01_23, (3, 0))]
        else:
            pairs = None
        if pairs:
            tris = [(np.float32([src[a], src[b], C]), np.float32([P[a], P[b], X]))
                    for (a, b), X, _ in pairs]
        else:
            # вогнутая фигура — две половинки по диагонали через "вдавленный" угол
            def cross2(u, v):
                return u[0] * v[1] - u[1] * v[0]
            cross = [cross2(P[i] - P[i - 1], P[(i + 1) % 4] - P[i]) for i in range(4)]
            major = np.sign(sum(np.sign(cross)))
            reflex = next((i for i in range(4) if np.sign(cross[i]) != major), 0)
            if reflex in (1, 3):
                tris = [(src[[1, 2, 3]], P[[1, 2, 3]]), (src[[1, 3, 0]], P[[1, 3, 0]])]
            else:
                tris = [(src[[0, 1, 2]], P[[0, 1, 2]]), (src[[0, 2, 3]], P[[0, 2, 3]])]
        for s3, d3 in tris:
            A = cv2.getAffineTransform(s3.astype(np.float32), d3.astype(np.float32))
            part = cv2.warpAffine(img, A, size, flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            tmask = np.zeros(warped.shape[:2], np.uint8)
            cv2.fillConvexPoly(tmask, d3.astype(np.int32), 255)
            cv2.copyTo(part, tmask, warped)

    roi = frame[y0:y1, x0:x1]
    a = warped[..., 3].astype(np.float32) * (1 / 255)
    rgb = cv2.cvtColor(warped, cv2.COLOR_BGRA2BGR)
    roi[:] = cv2.blendLinear(rgb, roi, a, 1 - a)


# ---------------------------------------------------------------- аниме (AnimeGANv2)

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


# ---------------------------------------------------------------- обработка (фоновый поток)

class State:
    """Общие настройки между интерфейсом и потоком обработки."""

    def __init__(self):
        self.enabled = True
        self.effect = 0
        self.strength = 1.0
        self.free_mode = False
        self.show_outline = True
        self.show_points = True

        self.view_size = (960, 540)   # размер области видео в окне
        self.frame = None             # готовый RGB-кадр для показа
        self.frame_seq = 0
        self.fps = 0.0
        self.ai_ms = 0.0
        self.anime_style = "Hayao v3"
        self.anime_toon = True        # рисовка: контуры + заливки поверх нейросети
        self.anime_info = ""          # скорость/устройство/статус аниме-нейросети
        self.cam_desc = ""
        self.status = "Запуск камеры…"
        self.error = None
        self.toast, self.toast_until = "", 0.0
        self.stop = False

        self.cameras = []             # названия камер
        self.camera_index = 0         # текущая камера
        self.cam_request = None       # индекс камеры, на которую надо переключиться

        self.images = []              # [(имя файла, BGRA-картинка)]
        self.image_idx = 0

    def notify(self, text):
        self.toast, self.toast_until = text, time.time() + 1.5


class Engine(threading.Thread):
    def __init__(self, st):
        super().__init__(daemon=True)
        self.st = st

    def run(self):
        try:
            self._run()
        except Exception as e:  # показываем ошибку в окне, а не молча падаем
            import traceback
            traceback.print_exc()
            self.st.error = f"Ошибка: {e}"

    def _run(self):
        st = self.st
        st.status = "Загрузка модели…"
        ensure_model()
        tracker = HandTracker()
        anime = None                  # создаётся при первом включении эффекта Anime

        filters = []
        last_poly, last_corners, last_seen = None, None, 0.0
        pinched, fist_down, last_gesture = False, False, 0.0
        fps_t = time.time()
        t_start = time.time()
        frame_id = 0
        cam = None

        while not st.stop:
            # ---- (пере)подключение камеры по запросу из интерфейса
            req = st.cam_request
            if req is not None:
                st.cam_request = None
                if cam is not None:
                    cam.release()
                st.frame, st.error, st.cam_desc = None, None, ""
                name = st.cameras[req] if req < len(st.cameras) else f"Камера {req}"
                st.status = f"Подключаю «{name}»…"
                cam = Camera(req)
                frame_id = 0
                filters, last_poly = [], None
                if cam.running:
                    st.camera_index = req
                    st.cam_desc = cam.desc
                    st.status = ""
                else:
                    st.error = f"Не удалось открыть «{name}» — выбери другую камеру"
            if cam is None or not cam.running:
                if cam is not None and st.error is None:
                    st.error = "Камера отключилась — выбери камеру"
                time.sleep(0.1)
                continue

            frame, frame_id = cam.read_new(frame_id)
            if frame is None:
                continue
            frame = cv2.flip(frame, 1)
            now = time.time()

            hands = tracker.detect(frame)
            st.ai_ms = tracker.ms

            # ---- жесты
            if len(hands) == 2:
                sp = pinch_spread(hands)
                if not pinched and sp < PINCH_ON:
                    pinched = True
                    if now - last_gesture > GESTURE_COOLDOWN:
                        st.enabled = not st.enabled
                        last_gesture = now
                        st.notify("Жест: " + ("включено" if st.enabled else "выключено"))
                elif pinched and sp > PINCH_OFF:
                    pinched = False
            else:
                pinched = False

            fist = any(is_fist(lm) for lm in hands)
            if fist and not fist_down and not st.enabled and now - last_gesture > GESTURE_COOLDOWN:
                st.effect = (st.effect + 1) % len(EFFECTS)
                if st.effect == IMAGE_EFFECT and not st.images:
                    st.effect = (st.effect + 1) % len(EFFECTS)
                last_gesture = now
                st.notify("Жест: " + EFFECTS[st.effect])
            fist_down = fist

            # ---- сглаживание
            if len(filters) != len(hands):
                filters = [(OneEuro(), OneEuro()) for _ in hands]
            tips = [(ft(lm[THUMB_TIP], now), fi(lm[INDEX_TIP], now))
                    for lm, (ft, fi) in zip(hands, filters)]

            # ---- фигура
            # corners — углы для картинки: верх-лево, верх-право, низ-право, низ-лево
            image = None
            if st.effect == IMAGE_EFFECT and st.images:
                image = st.images[min(st.image_idx, len(st.images) - 1)][1]
            poly = corners = None
            if len(tips) >= 2:
                (ta, ia), (tb, ib) = tips[0], tips[1]
                anchors = np.array([ia, ib, tb, ta])
                if st.free_mode:
                    poly = np.array([ta, ia, ib, tb])
                    corners = anchors
                else:
                    poly = cv2.boxPoints(cv2.minAreaRect(anchors.astype(np.float32)))
                    corners = orient_corners(poly, anchors)
            elif len(tips) == 1:
                th, ix = tips[0]
                aspect = image.shape[1] / image.shape[0] if image is not None else 16 / 9
                poly = rect_from_diagonal(th, ix, aspect)
                if poly is not None:
                    anchors = np.array([ix, [th[0], ix[1]], th, [ix[0], th[1]]])
                    corners = orient_corners(poly, anchors)

            if poly is not None:
                last_poly = poly.astype(np.int32)
                last_corners = corners
                last_seen = now
            elif now - last_seen > HOLD_TIME:
                last_poly = last_corners = None

            if st.enabled and last_poly is not None and not pinched:
                if st.effect == IMAGE_EFFECT:
                    if image is not None:
                        draw_image(frame, image, last_corners)
                elif st.effect == ANIME_EFFECT:
                    if anime is None:
                        anime = AnimeStylizer()
                    fh, fw = frame.shape[:2]
                    box = anime_box(last_poly, fw, fh)
                    if box is not None:
                        x0, y0, x1, y1 = box
                        anime.submit(frame[y0:y1, x0:x1].copy(), box, st.anime_style, st.anime_toon)
                    res = anime.get()
                    if res is not None:
                        draw_anime(frame, last_poly, res, min(1.0, st.strength))
                    st.anime_info = anime.status or (
                        f"anime {anime.ms:.0f} ms {anime.device}" if anime.device else "anime: запуск…")
                else:
                    apply_effect(frame, last_poly, st.effect, st.strength, now - t_start)
                if st.show_outline:
                    cv2.polylines(frame, [last_poly], True, (255, 255, 255), 2, cv2.LINE_AA)

            if st.show_points:
                for th, ix in tips:
                    cv2.circle(frame, tuple(th.astype(int)), 7, (0, 200, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(ix.astype(int)), 7, (255, 120, 0), -1, cv2.LINE_AA)

            # ---- готовим кадр под размер окна
            fh, fw = frame.shape[:2]
            vw, vh = st.view_size
            sc = min(vw / fw, vh / fh)
            if sc > 0:
                nw, nh = max(1, int(fw * sc)), max(1, int(fh * sc))
                if (nw, nh) != (fw, fh):
                    frame = cv2.resize(frame, (nw, nh),
                                       interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            st.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            st.frame_seq += 1

            dt = now - fps_t
            fps_t = now
            if dt > 0:
                st.fps = 0.9 * st.fps + 0.1 / dt

        if cam is not None:
            cam.release()
        if anime is not None:
            anime.stop = True
        tracker.close()


# ---------------------------------------------------------------- интерфейс

import tkinter as tk
from PIL import Image, ImageTk

BG = "#0f1014"
PANEL = "#17181d"
CARD = "#22242b"
CARD_HOVER = "#2c2f38"
FG = "#eceef3"
MUTED = "#8b909c"
ACCENT = "#7b6cff"
GREEN = "#2fcf7a"
RED = "#ff5a6a"
FONT = "Segoe UI"


class Pill(tk.Label):
    """Плоская кнопка с подсветкой при наведении и активным состоянием."""

    def __init__(self, parent, text, command, **kw):
        super().__init__(parent, text=text, bg=CARD, fg=FG, font=(FONT, 10),
                         padx=10, pady=6, cursor="hand2", **kw)
        self.command = command
        self.active = False
        self.color = ACCENT
        self.bind("<Button-1>", lambda e: self.command())
        self.bind("<Enter>", lambda e: self._paint(hover=True))
        self.bind("<Leave>", lambda e: self._paint())

    def set_active(self, active, color=ACCENT):
        if active != self.active or color != self.color:
            self.active, self.color = active, color
            self._paint()

    def _paint(self, hover=False):
        if self.active:
            self.config(bg=self.color, fg="#ffffff")
        else:
            self.config(bg=CARD_HOVER if hover else CARD, fg=FG)


class App:
    def __init__(self, root, st):
        self.root, self.st = root, st
        root.title("Hand Effects")
        root.configure(bg=BG)
        root.geometry("1360x820")
        root.minsize(900, 760)

        # --- видео
        self.view = tk.Frame(root, bg=BG)
        self.view.pack(side="left", fill="both", expand=True)
        self.video = tk.Label(self.view, bg=BG, bd=0)
        self.video.place(relx=0.5, rely=0.5, anchor="center")
        self.placeholder = tk.Label(self.view, text="", bg=BG, fg=MUTED, font=(FONT, 13))
        self.placeholder.place(relx=0.5, rely=0.5, anchor="center")
        self.view.bind("<Configure>", self._on_resize)
        self.photo = None
        self.seen_seq = -1

        # --- панель
        panel = tk.Frame(root, bg=PANEL, width=290)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        inner = tk.Frame(panel, bg=PANEL)
        inner.pack(fill="both", expand=True, padx=18, pady=18)

        self.power = tk.Label(inner, text="", font=(FONT, 12, "bold"), fg="#ffffff",
                              pady=11, cursor="hand2")
        self.power.pack(fill="x", pady=(0, 4))
        self.power.bind("<Button-1>", lambda e: self.toggle_enabled())

        self.toast = tk.Label(inner, text="", bg=PANEL, fg=ACCENT, font=(FONT, 9), anchor="w")
        self.toast.pack(fill="x")

        self._section(inner, "КАМЕРА")
        camrow = tk.Frame(inner, bg=PANEL)
        camrow.pack(fill="x")
        self.cam_btn = tk.Menubutton(camrow, text="", bg=CARD, fg=FG, activebackground=CARD_HOVER,
                                     activeforeground=FG, font=(FONT, 10), anchor="w", padx=10, pady=7,
                                     relief="flat", bd=0, highlightthickness=0, cursor="hand2",
                                     indicatoron=False)
        self.cam_btn.pack(side="left", fill="x", expand=True)
        self.cam_menu = tk.Menu(self.cam_btn, tearoff=False, bg=CARD, fg=FG, activebackground=ACCENT,
                                activeforeground="#ffffff", bd=0, font=(FONT, 10))
        self.cam_btn.config(menu=self.cam_menu)
        rescan = Pill(camrow, "⟳", self.rescan_cameras)
        rescan.config(padx=9, pady=7)
        rescan.pack(side="left", padx=(6, 0))
        self.shown_cam = None
        self._fill_camera_menu()

        self._section(inner, "ЭФФЕКТ")
        grid = tk.Frame(inner, bg=PANEL)
        grid.pack(fill="x")
        grid.columnconfigure((0, 1), weight=1, uniform="c")
        self.effect_btns = []
        labels = {ANIME_EFFECT: "✨  Anime", IMAGE_EFFECT: "🖼  Image (PNG)"}
        for i, name in enumerate(EFFECTS):
            b = Pill(grid, labels.get(i, name), lambda i=i: self.set_effect(i))
            last_odd = i == len(EFFECTS) - 1 and i % 2 == 0
            b.grid(row=i // 2, column=i % 2, columnspan=2 if last_odd else 1, sticky="ew",
                   padx=0 if last_odd else (0 if i % 2 == 0 else 3, 3 if i % 2 == 0 else 0), pady=3)
            self.effect_btns.append(b)

        # настройки выбранного эффекта: показывается только нужный блок
        ctx = tk.Frame(inner, bg=PANEL)
        ctx.pack(fill="x")
        self.ctx_image = tk.Frame(ctx, bg=PANEL)
        self.ctx_anime = tk.Frame(ctx, bg=PANEL)
        self.ctx_shown = None

        self._section(self.ctx_anime, "АНИМЕ-СТИЛЬ")
        srow = tk.Frame(self.ctx_anime, bg=PANEL)
        srow.pack(fill="x")
        self.style_btns = {}
        srow.columnconfigure((0, 1, 2), weight=1, uniform="st")
        for j, name in enumerate(ANIME_STYLES):
            b = Pill(srow, name, lambda n=name: self.set_style(n))
            b.config(padx=4, font=(FONT, 9))
            b.grid(row=j // 3, column=j % 3, sticky="ew", padx=(0 if j % 3 == 0 else 3, 0), pady=(0, 3))
            self.style_btns[name] = b
        self.toon_btn = Pill(self.ctx_anime, "Рисовка: контуры + заливки", self.toggle_toon)
        self.toon_btn.pack(fill="x", pady=(3, 0))

        self._section(self.ctx_image, "КАРТИНКА")
        imgrow = tk.Frame(self.ctx_image, bg=PANEL)
        imgrow.pack(fill="x")
        self.img_btn = tk.Menubutton(imgrow, text="", bg=CARD, fg=FG, activebackground=CARD_HOVER,
                                     activeforeground=FG, font=(FONT, 10), anchor="w", padx=10, pady=7,
                                     relief="flat", bd=0, highlightthickness=0, cursor="hand2",
                                     indicatoron=False)
        self.img_btn.pack(side="left", fill="x", expand=True)
        self.img_menu = tk.Menu(self.img_btn, tearoff=False, bg=CARD, fg=FG, activebackground=ACCENT,
                                activeforeground="#ffffff", bd=0, font=(FONT, 10))
        self.img_btn.config(menu=self.img_menu)
        add = Pill(imgrow, "＋", self.add_image)
        add.config(padx=9, pady=7)
        add.pack(side="left", padx=(6, 0))
        self._fill_image_menu()

        self._section(inner, "СИЛА")
        self.strength_var = tk.DoubleVar(value=st.strength)
        tk.Scale(inner, from_=0.2, to=3.0, resolution=0.1, orient="horizontal",
                 variable=self.strength_var, command=self._on_strength,
                 bg=PANEL, fg=FG, troughcolor=CARD, activebackground=ACCENT,
                 highlightthickness=0, bd=0, sliderrelief="flat", sliderlength=22,
                 width=10, font=(FONT, 9)).pack(fill="x")

        self._section(inner, "ФОРМА")
        seg = tk.Frame(inner, bg=PANEL)
        seg.pack(fill="x")
        seg.columnconfigure((0, 1), weight=1, uniform="s")
        self.rect_btn = Pill(seg, "Прямоугольник", lambda: self.set_mode(False))
        self.free_btn = Pill(seg, "По пальцам", lambda: self.set_mode(True))
        self.rect_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.free_btn.grid(row=0, column=1, sticky="ew", padx=(3, 0))

        self._section(inner, "ПОКАЗЫВАТЬ")
        tog = tk.Frame(inner, bg=PANEL)
        tog.pack(fill="x")
        tog.columnconfigure((0, 1), weight=1, uniform="t")
        self.outline_btn = Pill(tog, "Контур", self.toggle_outline)
        self.points_btn = Pill(tog, "Точки пальцев", self.toggle_points)
        self.outline_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.points_btn.grid(row=0, column=1, sticky="ew", padx=(3, 0))

        # --- низ панели
        bottom = tk.Frame(inner, bg=PANEL)
        bottom.pack(side="bottom", fill="x")
        tk.Label(bottom, justify="left", anchor="w", bg=PANEL, fg=MUTED, font=(FONT, 9),
                 text=("• 4 пальца в одну точку — вкл / выкл\n"
                       "• кулак (когда выкл) — след. эффект")).pack(fill="x")
        self.stats = tk.Label(bottom, text="", bg=PANEL, fg="#5d616c", font=("Consolas", 9), anchor="w", justify="left")
        self.stats.pack(fill="x", pady=(10, 0))

        # --- клавиши
        root.bind("<space>", lambda e: self.toggle_enabled())
        root.bind("<Key-e>", lambda e: self.next_effect())
        root.bind("<Key-i>", lambda e: self.add_image())
        root.bind("<Key-plus>", lambda e: self.bump(0.2))
        root.bind("<Key-equal>", lambda e: self.bump(0.2))
        root.bind("<Key-minus>", lambda e: self.bump(-0.2))
        root.bind("<Key-m>", lambda e: self.set_mode(not st.free_mode))
        root.bind("<Key-c>", lambda e: self.toggle_outline())
        root.bind("<Key-h>", lambda e: self.toggle_points())
        root.bind("<Escape>", lambda e: self.close())
        root.bind("<Key-q>", lambda e: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.refresh_controls()
        self.tick_video()
        self.tick_ui()

    def _section(self, parent, title):
        tk.Label(parent, text=title, bg=PANEL, fg=MUTED, font=(FONT, 8, "bold"),
                 anchor="w").pack(fill="x", pady=(10, 4))

    # --- действия
    def toggle_enabled(self):
        self.st.enabled = not self.st.enabled
        self.refresh_controls()

    def set_effect(self, i):
        if i == IMAGE_EFFECT and not self.st.images:
            self.add_image()          # картинок ещё нет — сразу предложить выбрать
            return
        self.st.effect = i
        self.refresh_controls()

    def set_style(self, name):
        self.st.anime_style = name
        self.refresh_controls()

    def toggle_toon(self):
        self.st.anime_toon = not self.st.anime_toon
        self.refresh_controls()

    def next_effect(self):
        i = (self.st.effect + 1) % len(EFFECTS)
        if i == IMAGE_EFFECT and not self.st.images:
            i = (i + 1) % len(EFFECTS)
        self.set_effect(i)

    # --- картинки
    def add_image(self):
        from tkinter import filedialog, messagebox
        paths = filedialog.askopenfilenames(
            parent=self.root, title="Выбери картинки",
            filetypes=[("Картинки", "*.png *.jpg *.jpeg *.webp *.bmp"), ("PNG", "*.png"), ("Все файлы", "*.*")])
        loaded = 0
        for p in paths:
            try:
                img = load_image(p)
            except Exception as e:
                messagebox.showerror("Hand Effects", f"{os.path.basename(p)}: {e}", parent=self.root)
                continue
            self.st.images.append((os.path.basename(p), img))
            loaded += 1
        if loaded:
            self.st.image_idx = len(self.st.images) - 1
            self.st.effect = IMAGE_EFFECT
            self.st.enabled = True
            self._fill_image_menu()
            self.refresh_controls()

    def select_image(self, i):
        self.st.image_idx = i
        self.st.effect = IMAGE_EFFECT
        self._fill_image_menu()
        self.refresh_controls()

    def remove_image(self):
        st = self.st
        if not st.images:
            return
        st.images.pop(min(st.image_idx, len(st.images) - 1))
        st.image_idx = max(0, min(st.image_idx, len(st.images) - 1))
        if not st.images and st.effect == IMAGE_EFFECT:
            st.effect = 0
        self._fill_image_menu()
        self.refresh_controls()

    def _fill_image_menu(self):
        st = self.st
        m = self.img_menu
        m.delete(0, "end")
        for i, (name, _img) in enumerate(st.images):
            m.add_command(label=("✓  " if i == st.image_idx else "     ") + name,
                          command=lambda i=i: self.select_image(i))
        if st.images:
            m.add_separator()
        m.add_command(label="Загрузить…", command=self.add_image)
        if st.images:
            m.add_command(label="Убрать текущую", command=self.remove_image)
        if st.images:
            name = st.images[min(st.image_idx, len(st.images) - 1)][0]
            if len(name) > 24:
                name = name[:23] + "…"
        else:
            name = "Нет картинок"
        self.img_btn.config(text=f"{name}   ▾")

    def set_mode(self, free):
        self.st.free_mode = free
        self.refresh_controls()

    def toggle_outline(self):
        self.st.show_outline = not self.st.show_outline
        self.refresh_controls()

    def toggle_points(self):
        self.st.show_points = not self.st.show_points
        self.refresh_controls()

    def select_camera(self, i):
        self.st.cam_request = i
        self._update_cam_label()

    def rescan_cameras(self):
        self.st.cameras = list_cameras()
        self._fill_camera_menu()

    def _fill_camera_menu(self):
        self.cam_menu.delete(0, "end")
        if not self.st.cameras:
            self.cam_menu.add_command(label="Камеры не найдены", state="disabled")
        for i, name in enumerate(self.st.cameras):
            self.cam_menu.add_command(label=name, command=lambda i=i: self.select_camera(i))
        self._update_cam_label()

    def _update_cam_label(self):
        st = self.st
        self.shown_cam = (st.camera_index, st.cam_request, len(st.cameras))
        i = st.cam_request if st.cam_request is not None else st.camera_index
        name = st.cameras[i] if i < len(st.cameras) else ("Нет камер" if not st.cameras else f"Камера {i}")
        if len(name) > 24:
            name = name[:23] + "…"
        self.cam_btn.config(text=f"{name}   ▾")

    def bump(self, d):
        self.st.strength = round(min(3.0, max(0.2, self.st.strength + d)), 1)
        self.strength_var.set(self.st.strength)

    def _on_strength(self, _v):
        self.st.strength = float(self.strength_var.get())

    def _on_resize(self, e):
        self.st.view_size = (max(1, e.width), max(1, e.height))

    def close(self):
        self.st.stop = True
        self.root.after(150, self.root.destroy)

    # --- обновление
    def refresh_controls(self):
        st = self.st
        self.power.config(text="●  ВКЛЮЧЕНО" if st.enabled else "●  ВЫКЛЮЧЕНО",
                          bg=GREEN if st.enabled else RED)
        for i, b in enumerate(self.effect_btns):
            b.set_active(i == st.effect)
        self.rect_btn.set_active(not st.free_mode)
        self.free_btn.set_active(st.free_mode)
        self.outline_btn.set_active(st.show_outline)
        self.points_btn.set_active(st.show_points)
        for name, b in self.style_btns.items():
            b.set_active(name == st.anime_style)
        self.toon_btn.set_active(st.anime_toon)
        want = {IMAGE_EFFECT: self.ctx_image, ANIME_EFFECT: self.ctx_anime}.get(st.effect)
        if want is not self.ctx_shown:
            if self.ctx_shown is not None:
                self.ctx_shown.pack_forget()
            if want is not None:
                want.pack(fill="x")
            self.ctx_shown = want

    def tick_video(self):
        st = self.st
        if st.frame_seq != self.seen_seq and st.frame is not None:
            self.seen_seq = st.frame_seq
            self.photo = ImageTk.PhotoImage(Image.fromarray(st.frame))
            self.video.config(image=self.photo)
            if self.placeholder.winfo_ismapped():
                self.placeholder.place_forget()
        self.root.after(5, self.tick_video)

    def tick_ui(self):
        st = self.st
        # жесты меняют состояние из потока обработки — синхронизируем кнопки
        self.refresh_controls()
        if abs(self.strength_var.get() - st.strength) > 0.05:
            self.strength_var.set(st.strength)
        msg = st.error or st.status
        if st.frame is None:
            # нет картинки (запуск / переключение камеры / ошибка) — показываем статус
            if self.photo is not None:
                self.video.config(image="")
                self.photo = None
            self.placeholder.config(text=msg or "")
            if not self.placeholder.winfo_ismapped():
                self.placeholder.place(relx=0.5, rely=0.5, anchor="center")
        if self.shown_cam != (st.camera_index, st.cam_request, len(st.cameras)):
            self._update_cam_label()
        self.toast.config(text=st.toast if time.time() < st.toast_until else "")
        anime = f" · {st.anime_info}" if st.effect == ANIME_EFFECT and st.anime_info else ""
        self.stats.config(text=f"{st.fps:4.1f} FPS · руки {st.ai_ms:4.1f} ms\n{st.cam_desc}"
                          + anime + (f"\n{st.error}" if st.error else ""))
        self.root.after(120, self.tick_ui)


def main():
    st = State()
    try:  # чёткий текст на экранах с масштабированием
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    st.cameras = list_cameras()
    st.cam_request = 0
    Engine(st).start()
    root = tk.Tk()
    App(root, st)
    root.mainloop()
    st.stop = True


if __name__ == "__main__":
    main()
