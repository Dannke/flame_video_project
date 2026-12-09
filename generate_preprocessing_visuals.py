"""
generate_preprocessing_visuals.py

Запуск:  python generate_preprocessing_visuals.py
Результат: папка preprocessing_visuals/ с готовыми изображениями для презентации
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import wiener
from pathlib import Path
import sys
import os

# ─── Настройки ────────────────────────────────────────────
FRAME_SOURCE   = "data/frames/1video"     # папка с кадрами, ИЛИ укажи VIDEO_PATH
VIDEO_PATH     = None              # "data/videos/myvideo.avi" — если хочешь брать прямо из видео
FRAME_INDEX    = 0                # какой кадр взять (если из видео)
OUTPUT_DIR     = "preprocessing_visuals"
DPI            = 150
# ──────────────────────────────────────────────────────────


def load_frame():
    """Загружает один кадр — из видео или из папки с кадрами."""
    if VIDEO_PATH and os.path.exists(VIDEO_PATH):
        cap = cv2.VideoCapture(VIDEO_PATH)
        cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_INDEX)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            sys.exit("Не удалось прочитать кадр из видео.")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frames = sorted(Path(FRAME_SOURCE).rglob("*.jpg"))
    if not frames:
        frames = sorted(Path(FRAME_SOURCE).rglob("*.png"))
    if not frames:
        sys.exit(f"Кадры не найдены в {FRAME_SOURCE}")

    idx = min(FRAME_INDEX, len(frames) - 1)
    frame = cv2.imread(str(frames[idx]))
    print(f"Загружен кадр: {frames[idx]}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def preprocess_chain(frame_rgb):
    """Полный конвейер предобработки. Возвращает каждый промежуточный результат."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

    eq   = cv2.equalizeHist(gray)

    wien_float = wiener(eq.astype(np.float64), mysize=15)
    wien_float = np.clip(wien_float, 0, 255)
    wien = wien_float.astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
    cla   = clahe.apply(wien)

    return gray, eq, wien, cla


# ══════════════════════════════════════════════════════════
# Изображение 1: Эквализация гистограммы — гистограммы до/после
# ══════════════════════════════════════════════════════════
def plot_histogram_equalization(gray, eq, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.patch.set_facecolor("#F4F8FB")

    def draw_hist(ax, img, color, title):
        hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
        ax.fill_between(range(256), hist, color=color, alpha=0.7)
        ax.plot(range(256), hist, color=color, linewidth=1.2)
        ax.set_xlim(0, 255)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("Яркость пикселя", fontsize=10)
        ax.set_ylabel("Количество пикселей", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("#FAFCFF")

    # Верхний ряд: изображения
    axes[0, 0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Исходный кадр (оттенки серого)", fontsize=13, fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(eq, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("После эквализации гистограммы", fontsize=13, fontweight="bold")
    axes[0, 1].axis("off")

    # Нижний ряд: гистограммы
    draw_hist(axes[1, 0], gray, "#2980B9", "ДО: яркости сгруппированы в узком диапазоне")
    draw_hist(axes[1, 1], eq,   "#27AE60", "ПОСЛЕ: равномерное распределение по [0, 255]")

    fig.suptitle("Шаг 1: Эквализация гистограммы", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = Path(out_dir) / "step1_histogram_equalization.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════
# Изображение 2: Фильтр Винера — фрагмент до/после
# ══════════════════════════════════════════════════════════
def plot_wiener_filter(eq, wien, out_dir):
    h, w = eq.shape

    # Берём фрагмент с интересной текстурой (центральная треть)
    y0, y1 = h // 3, 2 * h // 3
    x0, x1 = w // 4, 3 * w // 4
    crop_before = eq[y0:y1, x0:x1]
    crop_after  = wien[y0:y1, x0:x1]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor("#F4F8FB")

    # Полный кадр с прямоугольником фрагмента
    preview = cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(preview, (x0, y0), (x1, y1), (231, 76, 60), 3)
    axes[0].imshow(preview)
    axes[0].set_title("Полный кадр\n(красный — область фрагмента)", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(crop_before, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Фрагмент ДО\n(фильтр Винера)", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(crop_after, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Фрагмент ПОСЛЕ\n(шум подавлен, границы сохранены)", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    # Подпись с разностью — показывает что именно убрано
    diff = cv2.absdiff(crop_before, crop_after)
    axes[2].set_xlabel(f"Среднее изменение яркости: {diff.mean():.2f}  |  Макс: {diff.max()}", fontsize=9)

    fig.suptitle("Шаг 2: Фильтр Винера (ядро 15×15) — шумоподавление без потери контуров",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = Path(out_dir) / "step2_wiener_filter.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════
# Изображение 3: CLAHE — полный кадр до/после + зум на засветку
# ══════════════════════════════════════════════════════════
def plot_clahe(wien, cla, out_dir):
    h, w = wien.shape

    # Ищем область с наибольшей яркостью (зона пламени/блика)
    blurred = cv2.GaussianBlur(wien, (51, 51), 0)
    _, _, _, max_loc = cv2.minMaxLoc(blurred)
    mx, my = max_loc
    pad = min(h, w) // 5
    bx0 = max(0, mx - pad); bx1 = min(w, mx + pad)
    by0 = max(0, my - pad); by1 = min(h, my + pad)

    crop_h = by1 - by0
    shift  = crop_h // 2
    by0    = min(h - crop_h, by0 + shift)
    by1    = by0 + crop_h

    fig = plt.figure(figsize=(14, 7))
    fig.patch.set_facecolor("#F4F8FB")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.25)

    ax_full_before = fig.add_subplot(gs[0, 0])
    ax_full_after  = fig.add_subplot(gs[0, 1])
    ax_diff        = fig.add_subplot(gs[0, 2])
    ax_crop_before = fig.add_subplot(gs[1, 0])
    ax_crop_after  = fig.add_subplot(gs[1, 1])
    ax_hist        = fig.add_subplot(gs[1, 2])

    # Полные кадры
    ax_full_before.imshow(wien, cmap="gray", vmin=0, vmax=255)
    rect = plt.Rectangle((bx0, by0), bx1-bx0, by1-by0, edgecolor="#E74C3C", linewidth=2, fill=False)
    ax_full_before.add_patch(rect)
    ax_full_before.set_title("До CLAHE", fontsize=11, fontweight="bold"); ax_full_before.axis("off")

    ax_full_after.imshow(cla, cmap="gray", vmin=0, vmax=255)
    rect2 = plt.Rectangle((bx0, by0), bx1-bx0, by1-by0, edgecolor="#27AE60", linewidth=2, fill=False)
    ax_full_after.add_patch(rect2)
    ax_full_after.set_title("После CLAHE", fontsize=11, fontweight="bold"); ax_full_after.axis("off")

    # Карта изменений
    diff = cv2.absdiff(wien, cla).astype(np.float32)
    im = ax_diff.imshow(diff, cmap="hot", vmin=0, vmax=diff.max())
    ax_diff.set_title("Карта изменений\n(где CLAHE повлиял сильнее всего)", fontsize=10, fontweight="bold")
    ax_diff.axis("off")
    plt.colorbar(im, ax=ax_diff, fraction=0.046, pad=0.04)

    # Зум на зону засветки
    ax_crop_before.imshow(wien[by0:by1, bx0:bx1], cmap="gray", vmin=0, vmax=255)
    ax_crop_before.set_title("Зона блика — ДО\n(детали в тени не видны)", fontsize=10); ax_crop_before.axis("off")

    ax_crop_after.imshow(cla[by0:by1, bx0:bx1], cmap="gray", vmin=0, vmax=255)
    ax_crop_after.set_title("Зона блика — ПОСЛЕ\n(детали проявились)", fontsize=10); ax_crop_after.axis("off")

    # Гистограммы в зоне блика
    h_b = cv2.calcHist([wien[by0:by1, bx0:bx1]], [0], None, [256], [0, 256]).flatten()
    h_a = cv2.calcHist([cla[by0:by1,  bx0:bx1]], [0], None, [256], [0, 256]).flatten()
    ax_hist.plot(h_b, color="#2980B9", linewidth=1.4, label="До CLAHE",    alpha=0.8)
    ax_hist.plot(h_a, color="#27AE60", linewidth=1.4, label="После CLAHE", alpha=0.8)
    ax_hist.set_xlim(0, 255); ax_hist.grid(True, alpha=0.3)
    ax_hist.legend(fontsize=9); ax_hist.set_facecolor("#FAFCFF")
    ax_hist.set_title("Гистограммы в зоне блика", fontsize=10)
    ax_hist.set_xlabel("Яркость"); ax_hist.set_ylabel("Пикселей")

    fig.suptitle("Шаг 3: CLAHE (блоки 8×8, clipLimit=1.0) — адаптивная нормализация контраста",
                 fontsize=13, fontweight="bold")
    path = Path(out_dir) / "step3_clahe.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════
# Бонус: сводная схема всего конвейера (для слайда целиком)
# ══════════════════════════════════════════════════════════
def plot_pipeline_summary(gray, eq, wien, cla, out_dir):
    stages = [
        (gray, "Оригинал\n(grayscale)"),
        (eq,   "Эквализация\nгистограммы"),
        (wien, "Фильтр Винера\n(15×15)"),
        (cla,  "CLAHE\n(8×8, clip=1.0)"),
    ]
    colors = ["#7F8C8D", "#2980B9", "#8E44AD", "#27AE60"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    fig.patch.set_facecolor("#F0F5FA")

    for i, (img, label) in enumerate(stages):
        axes[i].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[i].set_title(f"{'→  ' if i > 0 else ''}Шаг {i}\n{label}",
                          fontsize=11, fontweight="bold", color=colors[i], pad=8)
        axes[i].axis("off")
        # Цветная рамка
        for spine in axes[i].spines.values():
            spine.set_edgecolor(colors[i]); spine.set_linewidth(3); spine.set_visible(True)

        # Стрелка между слайдами
        if i < 3:
            axes[i].annotate("", xy=(1.05, 0.5), xycoords="axes fraction",
                             xytext=(1.0, 0.5),
                             arrowprops=dict(arrowstyle="->", color=C if (C := colors[i]) else "#333",
                                             lw=2.0))

    fig.suptitle("Конвейер предобработки кадра", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = Path(out_dir) / "pipeline_summary.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════
def main():
    out = Path(OUTPUT_DIR)
    out.mkdir(exist_ok=True)

    print("Загрузка кадра...")
    frame = load_frame()

    print("Применение конвейера предобработки...")
    gray, eq, wien, cla = preprocess_chain(frame)

    print(f"\nГенерация изображений → {OUTPUT_DIR}/")
    plot_histogram_equalization(gray, eq, out)
    plot_wiener_filter(eq, wien, out)
    plot_clahe(wien, cla, out)
    plot_pipeline_summary(gray, eq, wien, cla, out)

    print(f"\nГотово. Файлы в папке: {out.resolve()}")
    print("  step1_histogram_equalization.png  — для слайда про эквализацию")
    print("  step2_wiener_filter.png            — для слайда про фильтр Винера")
    print("  step3_clahe.png                    — для слайда про CLAHE")
    print("  pipeline_summary.png               — общая схема для слайда-обзора")


if __name__ == "__main__":
    main()