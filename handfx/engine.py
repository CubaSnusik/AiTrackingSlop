"""Главный цикл обработки (фоновый поток): камера → руки → рамка → эффект."""

import threading
import time
import cv2
import numpy as np

from .anime import AnimeStylizer, anime_box, draw_anime
from .camera import Camera
from .config import (
    ANIME_EFFECT,
    EFFECTS,
    GESTURE_COOLDOWN,
    GRAB_OFF,
    GRAB_ON,
    GRAB_REACH,
    HOLD_TIME,
    IMAGE_EFFECT,
    INDEX_TIP,
    MIDDLE_TIP,
    PINCH3_OFF,
    PINCH3_ON,
    PINCH_OFF,
    PINCH_ON,
    THUMB_TIP,
)
from .effects import apply_effect
from .geometry import (
    nearest_edge,
    orient_corners,
    poly_distance,
    quad_from_three,
    rect_from_diagonal,
    screen_anchors,
)
from .hands import (
    HandTracker,
    OneEuro,
    ensure_model,
    hand_size,
    is_fist,
    pinch_spread,
    pinch_spread3,
    tri_area,
)
from .overlay import draw_image


class State:
    """Общие настройки между интерфейсом и потоком обработки."""

    def __init__(self):
        self.enabled = True
        self.effect = 0
        self.strength = 1.0
        self.free_mode = False
        self.three_finger = False     # рамка: 4 пальца двух рук / 3 пальца одной руки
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
        grab_edge = None              # какую сторону треугольника держит вторая рука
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

            # в режиме "3 пальца" рамку задаёт одна рука — та, у которой пальцы
            # раскрыты шире всего (вторая рука может свободно показывать жесты)
            main_hand = None
            if st.three_finger and hands:
                main_hand = max(range(len(hands)), key=lambda i: tri_area(hands[i]))

            # ---- жесты
            if st.three_finger:
                sp = pinch_spread3(hands[main_hand]) if main_hand is not None else None
                on, off = PINCH3_ON, PINCH3_OFF
            else:
                sp = pinch_spread(hands) if len(hands) == 2 else None
                on, off = PINCH_ON, PINCH_OFF
            if sp is not None:
                if not pinched and sp < on:
                    pinched = True
                    if now - last_gesture > GESTURE_COOLDOWN:
                        st.enabled = not st.enabled
                        last_gesture = now
                        st.notify("Жест: " + ("включено" if st.enabled else "выключено"))
                elif pinched and sp > off:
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
                filters = [(OneEuro(), OneEuro(), OneEuro()) for _ in hands]
            # (большой, указательный, средний) каждой руки, сглаженные
            tips = [(ft(lm[THUMB_TIP], now), fi(lm[INDEX_TIP], now), fm(lm[MIDDLE_TIP], now))
                    for lm, (ft, fi, fm) in zip(hands, filters)]

            # ---- фигура
            # corners — углы для картинки: верх-лево, верх-право, низ-право, низ-лево
            image = None
            if st.effect == IMAGE_EFFECT and st.images:
                image = st.images[min(st.image_idx, len(st.images) - 1)][1]
            poly = corners = None
            grab_pt = None
            if st.three_finger:
                tri = None
                if main_hand is not None:
                    th, ix, md = tips[main_hand]
                    if tri_area(hands[main_hand]) > 150:
                        tri = np.array([th, ix, md])

                # вторая рука щипком (большой + указательный) хватает треугольник
                # за ближайшую сторону и тянет — появляется 4-й угол
                other = [i for i in range(len(tips)) if i != main_hand]
                if tri is None or not other:
                    grab_edge = None
                else:
                    o = other[0]
                    oth, oix, _ = tips[o]
                    size = hand_size(hands[o])
                    ratio = np.linalg.norm(oth - oix) / size
                    p = (oth + oix) / 2
                    if grab_edge is None:
                        if ratio < GRAB_ON and poly_distance(tri, p) < GRAB_REACH * size:
                            grab_edge = nearest_edge(tri, p)
                    elif ratio > GRAB_OFF:
                        grab_edge = None
                    if grab_edge is not None:
                        grab_pt = p

                if tri is not None:
                    if grab_pt is None:
                        poly = tri                       # просто треугольник
                        q = quad_from_three(th, ix, md)  # для картинки: углы вокруг треугольника
                        corners = orient_corners(q, screen_anchors(q)) if q is not None else None
                    else:
                        # точка захвата встаёт между концами схваченной стороны
                        quad = np.insert(tri, grab_edge + 1, grab_pt, axis=0)
                        if st.free_mode:
                            poly = quad                  # неровный: точно по точкам
                        else:
                            poly = cv2.boxPoints(cv2.minAreaRect(quad.astype(np.float32)))
                        corners = orient_corners(poly, screen_anchors(poly))
            elif len(tips) >= 2:
                (ta, ia, _), (tb, ib, _) = tips[0], tips[1]
                anchors = np.array([ia, ib, tb, ta])
                if st.free_mode:
                    poly = np.array([ta, ia, ib, tb])
                    corners = anchors
                else:
                    poly = cv2.boxPoints(cv2.minAreaRect(anchors.astype(np.float32)))
                    corners = orient_corners(poly, anchors)
            elif len(tips) == 1:
                th, ix, _ = tips[0]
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
                    if image is not None and last_corners is not None:
                        if len(last_poly) == 3:
                            # треугольник: картинка натягивается на углы вокруг него
                            # и обрезается по треугольнику
                            tmp = frame.copy()
                            draw_image(tmp, image, last_corners)
                            m = np.zeros(frame.shape[:2], np.uint8)
                            cv2.fillPoly(m, [last_poly], 255)
                            cv2.copyTo(tmp, m, frame)
                        else:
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
                for i, (th, ix, md) in enumerate(tips):
                    cv2.circle(frame, tuple(th.astype(int)), 7, (0, 200, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(ix.astype(int)), 7, (255, 120, 0), -1, cv2.LINE_AA)
                    if st.three_finger and i == main_hand:
                        cv2.circle(frame, tuple(md.astype(int)), 7, (255, 80, 200), -1, cv2.LINE_AA)
                if grab_pt is not None:  # где вторая рука держит фигуру
                    cv2.circle(frame, tuple(grab_pt.astype(int)), 12, (255, 255, 255), 2, cv2.LINE_AA)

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
