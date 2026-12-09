"""Настройки и константы."""

import os

# корень проекта (папка над handfx/) — там лежат модели
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- руки (MediaPipe)
MODEL_PATH = os.path.join(ROOT, "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

DETECT_W = 480         # ширина кадра для нейросети (меньше — быстрее)

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (кончик, средний сустав)

# Сглаживание One Euro: при медленном движении убирает дрожание,
# при быстром почти не добавляет задержки.
EURO_MIN_CUTOFF = 2.0  # меньше — меньше дрожания в покое
EURO_BETA = 0.015      # больше — меньше задержки при быстрых движениях
HOLD_TIME = 0.25       # сек держать фигуру, если руки пропали

# ---- жесты
PINCH_ON = 0.45        # 4 пальца "вместе", если разброс < 0.45 размера ладони
PINCH_OFF = 0.9        # жест отпущен, когда разброс > 0.9 размера ладони
PINCH3_ON = 0.3        # то же для 3 пальцев одной руки (строже: пальцы рамки рядом
PINCH3_OFF = 0.7       # сводятся и при обычной маленькой рамке)
GESTURE_COOLDOWN = 0.6 # сек между срабатываниями жестов

# ---- захват треугольника второй рукой (щипок большой + указательный)
GRAB_ON = 0.35         # щипок: расстояние между пальцами < 0.35 размера ладони
GRAB_OFF = 0.55        # отпустил: > 0.55 размера ладони
GRAB_REACH = 1.5       # схватить можно, если щипок ближе к треугольнику, чем 1.5 ладони

# ---- камера
CAM_W, CAM_H, CAM_FPS = 1280, 720, 30

# ---- эффекты
EFFECTS = ["Blur", "Liquid Glass", "Prism", "Warp", "Negative", "B&W", "Neon", "ASCII", "Pixel", "Anime",
           "Image"]
ANIME_EFFECT = EFFECTS.index("Anime")   # нейросеть AnimeGAN на видеокарте
IMAGE_EFFECT = EFFECTS.index("Image")   # не фильтр, а наложение картинки (PNG) на фигуру
IMAGE_MAX_SIDE = 1280                   # большие картинки уменьшаем при загрузке
MAP_SCALE = 0.5        # карты искажений считаются в половинном разрешении (быстрее)

# ---- аниме
MODELS_DIR = os.path.join(ROOT, "models")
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
ANIME_MAX_AGE = 0.5    # сек: более старый результат не показываем (сцена могла смениться)
