"""Камеры: список, подбор быстрого режима, чтение в отдельном потоке."""

import threading
import time
import cv2

from .config import CAM_FPS, CAM_H, CAM_W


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
