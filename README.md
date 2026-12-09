# AiTrackingSlop

Эффекты в рамке между пальцами: камера отслеживает большие и указательные пальцы
обеих рук, между ними строится рамка, внутри которой работает выбранный эффект.
Рамку можно растягивать, крутить и перекручивать движением рук.

Эффекты: Blur, Liquid Glass, Prism, Warp, Negative, B&W, Anime (нейросеть AnimeGANv2/v3
на видеокарте + рисовка контурами), Image (PNG натягивается на рамку).

## Запуск

```
pip install -r requirements.txt
python hand_blur.py
```

Windows, Python 3.12. Модели (MediaPipe Hand Landmarker и AnimeGAN) скачиваются сами
при первом запуске. Для эффекта Anime нужна видеокарта NVIDIA (CUDA), без неё он
работает на процессоре, но медленно.

## Управление

- Свести 4 пальца (оба больших и оба указательных) в одну точку — вкл / выкл
- Сжать кулак, когда эффект выключен — следующий эффект
- Всё остальное — в панели справа. Клавиши: Space, E, I, + / −, M, C, H, Esc

## Модели

- [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
- [AnimeGANv2](https://github.com/TachibanaYoshino/AnimeGANv2) (ONNX от ailia-models)
- [AnimeGANv3](https://github.com/TachibanaYoshino/AnimeGANv3) — лицензия только для некоммерческого использования
