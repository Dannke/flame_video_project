"""
evaluate_accuracy.py

Сравнивает результаты алгоритма сегментации шихты
с ручной разметкой (LabelMe JSON).

Вычисляемые метрики:
    IoU (Intersection over Union) — основная метрика качества сегментации
    Precision  — точность: доля верно найденной шихты от всей найденной
    Recall     — полнота: доля найденной шихты от всей реальной
    F1-score   — гармоническое среднее Precision и Recall
    Pixel Accuracy — доля правильно классифицированных пикселей

Структура входных данных:
    data/corrected_frames/<video>/frame_000030.jpg  — скорректированный кадр
    data/corrected_frames/<video>/frame_000030.json — разметка LabelMe
    data/shikhta_results/<video>/frame_000030.jpg   — аннотированный кадр
                                                       (не используется напрямую)

Использование:
    python evaluate_accuracy.py
"""

import cv2
import json
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

from src.improved_shikhta_analyzer import ImprovedShikhtaAnalyzer
from src.polygon_gui import load_saved_polygon

# ─── ПАРАМЕТРЫ ────────────────────────────────────────────
CORRECTED_ROOT  = "data/corrected_frames"   # кадры + LabelMe JSON
POLYGONS_ROOT   = "data/shikhta_results"    # polygon.json
OUTPUT_DIR      = "results/accuracy_eval"  # куда сохранять отчёт
TARGET_SIZE     = (928, 576)
LABEL_NAME      = "shikhta"  # метка класса в LabelMe
# ──────────────────────────────────────────────────────────


# ─── Метрики ──────────────────────────────────────────────

def compute_metrics(pred_mask, gt_mask):
    """
    Вычисление метрик качества сегментации.

    Аргументы:
        pred_mask : бинарная маска алгоритма  (0/255, uint8)
        gt_mask   : бинарная маска разметки   (0/255, uint8)

    Возвращает:
        dict с метриками: iou, precision, recall, f1, pixel_accuracy
    """
    pred = (pred_mask > 0).astype(np.uint8)
    gt   = (gt_mask   > 0).astype(np.uint8)

    tp = int(np.sum((pred == 1) & (gt == 1)))  # верно найдена шихта
    fp = int(np.sum((pred == 1) & (gt == 0)))  # алгоритм нашёл, а шихты нет
    fn = int(np.sum((pred == 0) & (gt == 1)))  # шихта есть, алгоритм пропустил
    tn = int(np.sum((pred == 0) & (gt == 0)))  # верно найден фон

    iou            = tp / (tp + fp + fn)             if (tp + fp + fn) > 0 else 0.0
    precision      = tp / (tp + fp)                  if (tp + fp) > 0      else 0.0
    recall         = tp / (tp + fn)                  if (tp + fn) > 0      else 0.0
    f1             = 2 * precision * recall / (precision + recall) \
                     if (precision + recall) > 0 else 0.0
    pixel_accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp+tn+fp+fn) > 0 else 0.0

    return {
        'iou':            round(iou,            4),
        'precision':      round(precision,      4),
        'recall':         round(recall,         4),
        'f1':             round(f1,             4),
        'pixel_accuracy': round(pixel_accuracy, 4),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn
    }


# ─── Работа с LabelMe ─────────────────────────────────────

def labelme_to_mask(json_path, target_size):
    """
    Конвертация разметки LabelMe в бинарную маску.

    Читает все полигоны с меткой LABEL_NAME из JSON-файла LabelMe
    и закрашивает их в бинарной маске нужного размера.

    Аргументы:
        json_path   : путь к JSON-файлу LabelMe
        target_size : (width, height) целевой маски

    Возвращает:
        mask : бинарная маска (uint8, 0/255) или None при ошибке.
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Оригинальный размер изображения из JSON
    orig_h = data.get('imageHeight', target_size[1])
    orig_w = data.get('imageWidth',  target_size[0])

    mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    found = 0

    for shape in data.get('shapes', []):
        if shape.get('label', '').lower() != LABEL_NAME.lower():
            continue
        if shape.get('shape_type') not in ('polygon', 'rectangle'):
            continue
        pts = np.array(shape['points'], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        found += 1

    if found == 0:
        print(f"    ⚠ Метка '{LABEL_NAME}' не найдена в {Path(json_path).name}")
        return None

    # Масштабируем к TARGET_SIZE если размеры не совпадают
    if (orig_w, orig_h) != target_size:
        mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)

    return mask


# ─── Визуализация ─────────────────────────────────────────

def visualize_comparison(frame, gt_mask, pred_mask, metrics, save_path):
    """
    Сохраняет сравнительную визуализацию: кадр, GT, предсказание, разность.
    """
    fig = plt.figure(figsize=(16, 8))
    fig.patch.set_facecolor('#F0F5FA')
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.25)

    titles = [
        "Исходный кадр\n(после коррекции перспективы)",
        "Ручная разметка\n(Ground Truth)",
        "Результат алгоритма\n(предсказание)",
        "Карта ошибок\n(зелёный=TP, красный=FP, синий=FN)"
    ]

    # Карта ошибок (RGB)
    pred = (pred_mask > 0).astype(np.uint8)
    gt   = (gt_mask   > 0).astype(np.uint8)
    error_map = np.zeros((*pred.shape, 3), dtype=np.uint8)
    error_map[(pred == 1) & (gt == 1)] = [0,   200,  0]   # TP — зелёный
    error_map[(pred == 1) & (gt == 0)] = [220,  30,  30]  # FP — красный
    error_map[(pred == 0) & (gt == 1)] = [30,   80, 220]  # FN — синий

    images = [
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        gt_mask,
        pred_mask,
        error_map
    ]
    cmaps = ['none', 'gray', 'gray', 'none']

    for i, (img, title, cmap) in enumerate(zip(images, titles, cmaps)):
        ax = fig.add_subplot(gs[0, i])
        if cmap == 'none':
            ax.imshow(img)
        else:
            ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax.set_title(title, fontsize=10, fontweight='bold', pad=5)
        ax.axis('off')

    # Строка метрик
    ax_m = fig.add_subplot(gs[1, :])
    ax_m.axis('off')

    metrics_text = (
        f"IoU = {metrics['iou']:.3f}     "
        f"Precision = {metrics['precision']:.3f}     "
        f"Recall = {metrics['recall']:.3f}     "
        f"F1 = {metrics['f1']:.3f}     "
        f"Pixel Accuracy = {metrics['pixel_accuracy']:.3f}\n"
        f"TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}  TN={metrics['tn']}"
    )
    ax_m.text(0.5, 0.6, metrics_text, ha='center', va='center',
              fontsize=12, fontfamily='monospace',
              bbox=dict(boxstyle='round,pad=0.6', facecolor='#E8F4FD',
                        edgecolor='#1C7293', linewidth=1.5))

    fig.suptitle("Оценка точности сегментации шихты",
                 fontsize=14, fontweight='bold')
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()


def plot_summary(all_metrics, save_path):
    """
    Сводный график метрик по всем оцененным кадрам.
    """
    if not all_metrics:
        return

    keys   = ['iou', 'precision', 'recall', 'f1', 'pixel_accuracy']
    labels = ['IoU', 'Precision', 'Recall', 'F1', 'Pixel Acc.']
    colors = ['#065A82', '#1C7293', '#02C39A', '#E67E22', '#8E44AD']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#F0F5FA')

    # График 1: метрики по каждому кадру
    x = range(len(all_metrics))
    for key, label, color in zip(keys, labels, colors):
        axes[0].plot(x, [m[key] for m in all_metrics],
                     marker='o', label=label, color=color, linewidth=1.5)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlabel('Кадр (индекс)')
    axes[0].set_ylabel('Значение метрики')
    axes[0].set_title('Метрики по кадрам', fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_facecolor('#FAFCFF')

    # График 2: средние значения (столбчатая диаграмма)
    means = [np.mean([m[k] for m in all_metrics]) for k in keys]
    stds  = [np.std ([m[k] for m in all_metrics]) for k in keys]
    bars  = axes[1].bar(labels, means, color=colors, alpha=0.85,
                        yerr=stds, capsize=5, edgecolor='white', linewidth=1.2)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title('Средние значения метрик', fontweight='bold')
    axes[1].set_ylabel('Значение метрики')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_facecolor('#FAFCFF')
    for bar, mean in zip(bars, means):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.02,
                     f'{mean:.3f}', ha='center', fontsize=10, fontweight='bold')

    plt.suptitle('Сводная оценка точности алгоритма сегментации шихты',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"✓ Сводный график → {save_path}")


# ─── Основная логика ──────────────────────────────────────

def evaluate_video(video_name):
    """
    Оценка точности для всех размеченных кадров одного видео.
    """
    corrected_dir = os.path.join(CORRECTED_ROOT, video_name)
    polygons_dir  = os.path.join(POLYGONS_ROOT, video_name, "polygons")
    out_dir       = os.path.join(OUTPUT_DIR, video_name)
    os.makedirs(out_dir, exist_ok=True)

    # Загружаем полигон и создаём анализатор
    polygon = load_saved_polygon(polygons_dir, video_name)
    if polygon is None:
        print(f"  ⚠ Полигон не найден, пропускаю {video_name}")
        return []

    # Получаем полигон в координатах СКОРРЕКТИРОВАННОГО кадра
    # (правильный шестиугольник = dst_points трансформера)
    from src.perspective_transform_hexagon import HexagonPerspectiveTransformer
    transformer = HexagonPerspectiveTransformer(
        src_points=polygon,
        dst_width=TARGET_SIZE[0],
        dst_height=TARGET_SIZE[1]
    )
    corrected_polygon = [(int(x), int(y)) for x, y in transformer.dst_points]

    analyzer = ImprovedShikhtaAnalyzer(
        polygon=corrected_polygon,
        target_size=TARGET_SIZE
    )
        

    # Ищем все JSON-файлы разметки LabelMe
    json_files = sorted(glob.glob(os.path.join(corrected_dir, "*.json")))
    if not json_files:
        print(f"  ⚠ JSON-файлы разметки не найдены в {corrected_dir}")
        print(f"     Запустите: labelme {corrected_dir}")
        return []

    print(f"  Найдено размеченных кадров: {len(json_files)}")
    video_metrics = []

    for jf in json_files:
        frame_name = Path(jf).stem
        img_path   = os.path.join(corrected_dir, frame_name + ".jpg")

        if not os.path.exists(img_path):
            img_path = os.path.join(corrected_dir, frame_name + ".png")
        if not os.path.exists(img_path):
            print(f"    ⚠ Кадр не найден: {frame_name}")
            continue

        frame = cv2.imread(img_path)
        if frame is None:
            continue

        # Ground Truth из LabelMe
        gt_mask = labelme_to_mask(jf, TARGET_SIZE)
        if gt_mask is None:
            continue

        # Предсказание алгоритма
        gray, preprocessed = analyzer.preprocess_frame(frame)
        pred_mask = analyzer.segment_shikhta_adaptive(
            preprocessed, analyzer._polygon_mask, frame=frame
        )

        # Метрики
        metrics = compute_metrics(pred_mask, gt_mask)
        metrics['frame'] = frame_name
        video_metrics.append(metrics)

        # Визуализация для каждого кадра
        vis_path = os.path.join(out_dir, f"{frame_name}_comparison.png")
        visualize_comparison(frame, gt_mask, pred_mask, metrics, vis_path)

        print(f"    {frame_name}: "
              f"IoU={metrics['iou']:.3f}  "
              f"F1={metrics['f1']:.3f}  "
              f"Prec={metrics['precision']:.3f}  "
              f"Rec={metrics['recall']:.3f}")

    return video_metrics


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    video_dirs = sorted([
        d.name for d in Path(CORRECTED_ROOT).iterdir()
        if d.is_dir()
    ])

    if not video_dirs:
        print(f"Скорректированные кадры не найдены в {CORRECTED_ROOT}")
        print("Сначала запустите: python save_corrected_frames.py")
        return

    all_metrics   = []
    video_summary = {}

    for video_name in video_dirs:
        print(f"\n=== {video_name} ===")
        metrics = evaluate_video(video_name)
        if not metrics:
            continue

        all_metrics.extend(metrics)
        video_summary[video_name] = {
            'frames_evaluated': len(metrics),
            'iou':            {'mean': round(np.mean([m['iou']            for m in metrics]), 4),
                               'std':  round(np.std ([m['iou']            for m in metrics]), 4)},
            'precision':      {'mean': round(np.mean([m['precision']      for m in metrics]), 4),
                               'std':  round(np.std ([m['precision']      for m in metrics]), 4)},
            'recall':         {'mean': round(np.mean([m['recall']         for m in metrics]), 4),
                               'std':  round(np.std ([m['recall']         for m in metrics]), 4)},
            'f1':             {'mean': round(np.mean([m['f1']             for m in metrics]), 4),
                               'std':  round(np.std ([m['f1']             for m in metrics]), 4)},
            'pixel_accuracy': {'mean': round(np.mean([m['pixel_accuracy'] for m in metrics]), 4),
                               'std':  round(np.std ([m['pixel_accuracy'] for m in metrics]), 4)},
        }

        # Сводный график для видео
        plot_summary(
            metrics,
            os.path.join(OUTPUT_DIR, video_name, f"{video_name}_summary.png")
        )

    if not all_metrics:
        print("\nНет данных для оценки. Выполните разметку в LabelMe.")
        return

    # ─── Итоговый отчёт ───────────────────────────────────
    import json as json_module

    report = {
        'total_frames_evaluated': len(all_metrics),
        'overall': {
            'iou':            round(np.mean([m['iou']            for m in all_metrics]), 4),
            'precision':      round(np.mean([m['precision']      for m in all_metrics]), 4),
            'recall':         round(np.mean([m['recall']         for m in all_metrics]), 4),
            'f1':             round(np.mean([m['f1']             for m in all_metrics]), 4),
            'pixel_accuracy': round(np.mean([m['pixel_accuracy'] for m in all_metrics]), 4),
        },
        'per_video': video_summary,
        'per_frame': all_metrics
    }

    report_path = os.path.join(OUTPUT_DIR, "accuracy_report.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json_module.dump(report, f, indent=2, ensure_ascii=False)

    # Сводный график по всем видео
    plot_summary(all_metrics, os.path.join(OUTPUT_DIR, "overall_summary.png"))

    print("\n" + "="*55)
    print("ИТОГОВЫЕ МЕТРИКИ ТОЧНОСТИ")
    print("="*55)
    for k, v in report['overall'].items():
        print(f"  {k:<20} {v:.4f}")
    print(f"\nОтчёт сохранён: {report_path}")
    print(f"Графики:         {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
