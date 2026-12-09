"""Геометрия рамки: прямоугольники, порядок углов, пересечения."""

import cv2
import numpy as np


def quad_from_three(a, b, c, min_area=150.0):
    """Четырёхугольник по трём пальцам: они — три угла, четвёртый достраивается
    до параллелограмма. "Опорным" (вершиной между двумя сторонами) берём угол
    треугольника с самым большим углом — так фигура ближе к прямоугольнику.
    Возвращает 4 точки по кругу или None, если пальцы почти на одной линии."""
    pts = [np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)]
    u, v = pts[1] - pts[0], pts[2] - pts[0]
    if abs(u[0] * v[1] - u[1] * v[0]) / 2 < min_area:
        return None

    def angle(i):
        p, q = pts[(i + 1) % 3] - pts[i], pts[(i + 2) % 3] - pts[i]
        cos = np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q) + 1e-9)
        return np.arccos(np.clip(cos, -1, 1))

    i = max(range(3), key=angle)
    V, P, Q = pts[i], pts[(i + 1) % 3], pts[(i + 2) % 3]
    return np.array([V, P, P + Q - V, Q])


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def nearest_edge(poly, p):
    """Индекс стороны poly[i]–poly[i+1], ближайшей к точке p."""
    n = len(poly)
    return min(range(n), key=lambda i: _seg_dist(p, poly[i], poly[(i + 1) % n]))


def poly_distance(poly, p):
    """Расстояние от точки до фигуры (0, если точка внутри)."""
    d = cv2.pointPolygonTest(np.asarray(poly, np.float32), (float(p[0]), float(p[1])), True)
    return max(0.0, -d)


def screen_anchors(poly):
    """Углы описанного прямоугольника по экрану (TL, TR, BR, BL) — чтобы картинка
    на рамке стояла "прямо", когда нет других подсказок об ориентации."""
    (x0, y0), (x1, y1) = poly.min(axis=0), poly.max(axis=0)
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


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
