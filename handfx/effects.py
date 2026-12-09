"""Эффекты внутри рамки: каждый получает кусок кадра и маску фигуры."""

import math
import cv2
import numpy as np

from .config import MAP_SCALE


# ---- Neon: "псевдо-тепловизор" — шкала от розового (холодно) до жёлтого (тепло)
_NEON_STOPS = [  # (позиция 0..1, цвет RGB)
    (0.00, (255, 20, 110)),
    (0.30, (255, 0, 170)),
    (0.45, (150, 0, 255)),
    (0.57, (40, 80, 255)),
    (0.68, (0, 200, 255)),
    (0.82, (40, 255, 140)),
    (1.00, (235, 255, 60)),
]


def _build_lut(stops):
    xs = np.array([p for p, _ in stops])
    rgb = np.array([c for _, c in stops], np.float32)
    t = np.linspace(0, 1, 256)
    lut = np.stack([np.interp(t, xs, rgb[:, i]) for i in (2, 1, 0)], axis=1)  # → BGR
    return lut.astype(np.uint8).reshape(256, 1, 3)


_NEON_LUT = _build_lut(_NEON_STOPS)
_neon_range = {"lo": None, "hi": None}  # сглаженный между кадрами диапазон "температуры"


def fx_neon(roi, mask, c, t, k):
    """Неон как у тепловизора: тёплое (кожа) — зелёно-жёлтое, остальное — синее/розовое."""
    h, w = roi.shape[:2]
    sw, sh = max(2, w // 2), max(2, h // 2)
    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    b, g, r = cv2.split(small)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    # "тепло": насколько пиксель красноватый (кожа) + немного яркости
    heat = (r - b) * 1.2 + (r - g) * 0.4 + lum * 0.2
    heat = cv2.GaussianBlur(heat, (0, 0), 2.0)

    m = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
    vals = heat[m][::5]
    if vals.size > 10:
        lo, hi = np.percentile(vals, (2, 98))
        if _neon_range["lo"] is None:
            _neon_range.update(lo=lo, hi=hi)
        else:  # плавно, чтобы цвета не мигали от кадра к кадру
            _neon_range["lo"] += 0.15 * (lo - _neon_range["lo"])
            _neon_range["hi"] += 0.15 * (hi - _neon_range["hi"])
    lo, hi = _neon_range["lo"] or 0.0, _neon_range["hi"] or 1.0
    x = (heat - lo) / max(hi - lo, 1.0)
    x = np.clip((x - 0.5) * k + 0.5, 0, 1)        # сила = контраст шкалы
    col = cv2.applyColorMap((x * 255).astype(np.uint8), _NEON_LUT)

    # тонкие светящиеся контуры, как на референсе
    e = cv2.Canny(cv2.GaussianBlur(lum.astype(np.uint8), (3, 3), 0), 30, 80)
    e = cv2.GaussianBlur(e, (3, 3), 0)
    col = cv2.addWeighted(col, 1.0, cv2.applyColorMap(e, _NEON_LUT), 0.35, 0)
    return cv2.resize(col, (w, h), interpolation=cv2.INTER_LINEAR)


# ---- ASCII: картинка из символов
ASCII_RAMP = " .:-=+*#%@"   # от тёмного к светлому
_ascii_atlas = {}           # (ширина, высота клетки) → маски символов
_ASCII_GAMMA = (255 * (np.arange(256) / 255) ** 0.6).astype(np.uint8)


def _glyphs(cw, ch):
    """Маски всех символов для клетки cw x ch (рисуем один раз и кэшируем)."""
    key = (cw, ch)
    if key not in _ascii_atlas:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), base = cv2.getTextSize("@", font, 1.0, 1)
        scale = min((cw - 1) / tw, (ch - 2) / (th + base))
        thick = 1 if cw < 12 else 2
        atlas = np.zeros((len(ASCII_RAMP), ch, cw), np.uint8)
        for i, s in enumerate(ASCII_RAMP):
            (sw, sh), _ = cv2.getTextSize(s, font, scale, thick)
            org = ((cw - sw) // 2, (ch + sh) // 2)
            cv2.putText(atlas[i], s, org, font, scale, 255, thick, cv2.LINE_AA)
        _ascii_atlas[key] = atlas
    return _ascii_atlas[key]


def fx_ascii(roi, mask, c, t, k, origin=(0, 0)):
    """Каждая клетка заменяется символом по яркости, цвет — средний цвет клетки.
    origin — где этот кусок лежит в кадре: сетка привязана к кадру, поэтому
    символы не "плывут", когда двигается рамка."""
    cw = int(np.clip(round(10 * k), 4, 30))
    ch = int(round(cw * 1.6))
    h, w = roi.shape[:2]
    ox, oy = origin[0] % cw, origin[1] % ch
    gw, gh = -(-(w + ox) // cw), -(-(h + oy) // ch)   # клеток (округление вверх)
    # добиваем до целого числа клеток, чтобы каждая клетка = ровно cw x ch пикселей кадра
    src = cv2.copyMakeBorder(roi, oy, gh * ch - h - oy, ox, gw * cw - w - ox, cv2.BORDER_REPLICATE)

    small = cv2.resize(src, (gw, gh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # фиксированная кривая яркости (не зависит от содержимого рамки, поэтому
    # символы не мерцают при её движении); поднимаем средние тона — символы плотнее
    gray = cv2.LUT(gray, _ASCII_GAMMA)
    idx = (gray.astype(np.int32) * len(ASCII_RAMP)) // 256

    glyph = _glyphs(cw, ch)[idx]                                  # (gh, gw, ch, cw)
    m = glyph.transpose(0, 2, 1, 3).reshape(gh * ch, gw * cw)
    # цвет символа — оттенок клетки, но всегда яркий: яркость передаёт сам символ
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=1.3)
    hsv[..., 2] = cv2.convertScaleAbs(hsv[..., 2], alpha=0.45, beta=140)
    color = cv2.resize(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), (gw * cw, gh * ch),
                       interpolation=cv2.INTER_NEAREST)
    out = cv2.multiply(color, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), scale=1 / 255)
    return out[oy:oy + h, ox:ox + w]


def fx_pixel(roi, mask, c, t, k, origin=(0, 0)):
    """Пикселизация: каждый блок — средний цвет. Сетка привязана к кадру
    (origin — где кусок лежит в кадре), поэтому блоки не "плывут" за рамкой."""
    b = int(np.clip(round(16 * k), 3, 64))
    h, w = roi.shape[:2]
    ox, oy = origin[0] % b, origin[1] % b
    gw, gh = -(-(w + ox) // b), -(-(h + oy) // b)
    # добиваем до целого числа блоков, чтобы каждый блок = ровно b x b пикселей кадра
    src = cv2.copyMakeBorder(roi, oy, gh * b - h - oy, ox, gw * b - w - ox, cv2.BORDER_REPLICATE)
    small = cv2.resize(src, (gw, gh), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (gw * b, gh * b), interpolation=cv2.INTER_NEAREST)
    return big[oy:oy + h, ox:ox + w]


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


# порядок совпадает с config.EFFECTS (Anime и Image рисуются отдельно, не через этот список)
EFFECT_FUNCS = [fx_blur, fx_liquid_glass, fx_prism, fx_warp, fx_negative, fx_grayscale, fx_neon,
                fx_ascii, fx_pixel]
# эффекты с сеткой, привязанной к кадру: им нужно знать, где кусок лежит в кадре
_GRID_FX = (fx_ascii, fx_pixel)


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
    fn = EFFECT_FUNCS[effect_idx]
    if fn in _GRID_FX:
        out = fn(roi, mask, c, t, strength, origin=(x0, y0))
    else:
        out = fn(roi, mask, c, t, strength)
    cv2.copyTo(out, mask, roi)  # пишет прямо в frame
