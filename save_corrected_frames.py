"""
save_corrected_frames.py

Сохраняет кадры с применённой перспективной коррекцией в папку
data/corrected_frames/<video_name>/

Использование:
    python save_corrected_frames.py

Настройки — в секции ПАРАМЕТРЫ ниже.
"""

import cv2
import json
import os
import glob
from pathlib import Path
import numpy as np

from src.perspective_transform_hexagon import HexagonPerspectiveTransformer
from src.polygon_gui import load_saved_polygon

# ─── ПАРАМЕТРЫ ────────────────────────────────────────────
FRAMES_ROOT         = "data/frames"         # папка с исходными кадрами
CORRECTED_ROOT      = "data/corrected_frames"  # куда сохранять
POLYGONS_ROOT       = "data/shikhta_results"   # где лежат polygon.json
TARGET_SIZE         = (928, 576)
SAVE_EVERY_N        = 10   # 1 = все кадры, 5 = каждый 5-й (для экономии места)
MAX_FRAMES          = 50  # максимум кадров на видео (None = без ограничения)
# ──────────────────────────────────────────────────────────


def load_transformer(video_name):
    """
    Загружает конфигурацию перспективного трансформера для видео.
    Ищет polygon.json в папке polygons/ внутри результатов видео.
    """
    polygons_dir = os.path.join(POLYGONS_ROOT, video_name, "polygons")
    polygon = load_saved_polygon(polygons_dir, video_name)

    if polygon is None:
        print(f"  ⚠ Полигон не найден для {video_name}. Пропускаю.")
        return None

    transformer = HexagonPerspectiveTransformer(
        src_points=polygon,
        dst_width=TARGET_SIZE[0],
        dst_height=TARGET_SIZE[1]
    )
    print(f"  ✓ Полигон загружен: {len(polygon)} точек")
    return transformer


def save_corrected_frames(video_name, transformer):
    """
    Применяет перспективную коррекцию к кадрам и сохраняет результат.
    """
    frames_dir = os.path.join(FRAMES_ROOT, video_name)
    out_dir    = os.path.join(CORRECTED_ROOT, video_name)
    os.makedirs(out_dir, exist_ok=True)

    frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_files:
        print(f"  ⚠ Кадры не найдены в {frames_dir}")
        return 0

    # Применяем ограничения
    frame_files = frame_files[::SAVE_EVERY_N]
    if MAX_FRAMES is not None:
        frame_files = frame_files[:MAX_FRAMES]

    saved = 0
    for i, fpath in enumerate(frame_files):
        frame = cv2.imread(fpath)
        if frame is None:
            continue

        # Применяем перспективную коррекцию
        corrected = transformer.transform(frame)

        # Сохраняем с тем же именем файла
        out_path = os.path.join(out_dir, Path(fpath).name)
        cv2.imwrite(out_path, corrected)
        saved += 1

        if (i + 1) % 10 == 0:
            print(f"  Обработано: {i + 1}/{len(frame_files)}")

    print(f"  ✓ Сохранено {saved} скорректированных кадров → {out_dir}")
    return saved


def main():
    os.makedirs(CORRECTED_ROOT, exist_ok=True)

    # Ищем все папки с видео в FRAMES_ROOT
    video_dirs = sorted([
        d for d in Path(FRAMES_ROOT).iterdir()
        if d.is_dir()
    ])

    if not video_dirs:
        print(f"Папки с кадрами не найдены в {FRAMES_ROOT}")
        return

    print(f"Найдено видео: {len(video_dirs)}\n")

    for vdir in video_dirs:
        video_name = vdir.name
        print(f"=== {video_name} ===")

        transformer = load_transformer(video_name)
        if transformer is None:
            continue

        save_corrected_frames(video_name, transformer)
        print()

    print("Готово. Скорректированные кадры находятся в:", CORRECTED_ROOT)
    print("Теперь можно открыть папку в LabelMe для разметки:")
    print(f"  labelme {CORRECTED_ROOT}")


if __name__ == "__main__":
    main()