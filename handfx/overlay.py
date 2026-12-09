"""Картинки (PNG): загрузка и натягивание на рамку."""

import cv2
import numpy as np

from .config import IMAGE_MAX_SIDE
from .geometry import seg_intersection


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
