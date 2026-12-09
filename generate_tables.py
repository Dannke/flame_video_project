"""
generate_tables.py

Читает JSON-файлы из results/shikhta_metrics/ и создаёт
Excel-файл с двумя таблицами:

  Лист 1 — Сводная таблица по видеозаписям
  Лист 2 — Отклонения от равновесного состояния
"""

import json
import os
import glob
import numpy as np
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side, numbers
)
from openpyxl.utils import get_column_letter

# ─── ПАРАМЕТРЫ ────────────────────────────────────────────
METRICS_DIR        = "results/shikhta_metrics"   # сводные summary.json
FULL_METRICS_DIR   = "data/shikhta_results"      # полные _metrics.json с frames[]
OUTPUT_PATH        = "results/shikhta_tables.xlsx"
# ──────────────────────────────────────────────────────────

# ─── Цвета ────────────────────────────────────────────────
CLR_HEADER1 = "065A82"   # тёмно-синий — заголовки групп
CLR_HEADER2 = "1C7293"   # бирюзовый — подзаголовки колонок
CLR_HEADER3 = "2E86AB"   # светлее — дополнительные группы
CLR_ROW_ODD = "EEF6FB"   # светло-голубой — нечётные строки
CLR_ROW_EVN = "FFFFFF"   # белый — чётные строки
CLR_TOTAL   = "D0E8F2"   # итоговая строка
CLR_WHITE   = "FFFFFF"
CLR_BLACK   = "000000"


def thin_border():
    s = Side(border_style="thin", color="B0C4CE")
    return Border(left=s, right=s, top=s, bottom=s)


def hdr_font(size=10, bold=True):
    return Font(name="Arial", size=size, bold=bold, color=CLR_WHITE)


def cell_font(size=10, bold=False, color=CLR_BLACK):
    return Font(name="Arial", size=size, bold=bold, color=color)


def fill(color):
    return PatternFill("solid", fgColor=color)


def center():
    return Alignment(horizontal="center", vertical="center", wrap_text=True)


def right_align():
    return Alignment(horizontal="right", vertical="center")


def set_header(ws, row, col, text, color=CLR_HEADER1, size=10):
    c = ws.cell(row=row, column=col, value=text)
    c.font      = hdr_font(size=size)
    c.fill      = fill(color)
    c.alignment = center()
    c.border    = thin_border()
    return c


def set_data(ws, row, col, value, bg=CLR_ROW_ODD, fmt=None, bold=False):
    c = ws.cell(row=row, column=col, value=value)
    c.font      = cell_font(bold=bold, color="0A2840")
    c.fill      = fill(bg)
    c.alignment = center()
    c.border    = thin_border()
    if fmt:
        c.number_format = fmt
    return c


# ─── Загрузка данных ──────────────────────────────────────

def _load_json(fpath):
    with open(fpath, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_frames_for(video_name):
    """
    Ищет покадровые данные для видео в двух местах:
      1. data/shikhta_results/<video>/<video>_metrics.json  (save_metrics)
      2. data/shikhta_results/<video>/*.json                (любой json с 'frames')
    Возвращает список frames или [].
    """
    candidates = [
        os.path.join(FULL_METRICS_DIR, video_name, f"{video_name}_metrics.json"),
        os.path.join(FULL_METRICS_DIR, video_name, f"{video_name}_summary.json"),
    ]
    # Добавляем все JSON в папке видео
    pattern = os.path.join(FULL_METRICS_DIR, video_name, "*.json")
    candidates += sorted(glob.glob(pattern))

    for fpath in candidates:
        if not os.path.exists(fpath):
            continue
        try:
            raw = _load_json(fpath)
            frames = []
            if "frames" in raw and isinstance(raw["frames"], list):
                frames = raw["frames"]
            elif "per_frame" in raw and isinstance(raw["per_frame"], list):
                frames = raw["per_frame"]
            if frames:
                print(f"    + frames найдены: {fpath} ({len(frames)} шт.)")
                return frames
        except Exception:
            continue
    return []


def load_json_files():
    """
    Загружает данные для таблиц из двух источников:
      - METRICS_DIR (results/shikhta_metrics/) — summary-файлы для Таблицы 1
      - FULL_METRICS_DIR (data/shikhta_results/) — полные файлы с frames[] для Таблицы 2

    Логика:
      Для каждого summary-файла пытается найти соответствующий полный файл
      с покадровыми данными. Если не нашёл — Таблица 2 заполняется приближённо
      из summary (без σ и экстремумов).
    """
    files = sorted(glob.glob(os.path.join(METRICS_DIR, "*.json")))
    if not files:
        print(f"JSON-файлы не найдены в {METRICS_DIR}")
        return []

    records = []
    for fpath in files:
        try:
            raw = _load_json(fpath)
        except Exception as e:
            print(f"  ⚠ Ошибка чтения {fpath}: {e}")
            continue

        # Извлекаем summary
        if "summary" in raw:
            summary = raw["summary"]
            frames  = raw.get("frames", [])
        elif "total_frames" in raw:
            summary = raw
            frames  = raw.get("per_frame", [])
        else:
            print(f"  ⚠ Неизвестный формат: {fpath}")
            continue

        video_name = Path(fpath).stem
        for suffix in ("_summary", "_metrics", "_report"):
            video_name = video_name.replace(suffix, "")

        # Если frames пустой — ищем в data/shikhta_results/
        if not frames:
            frames = _find_frames_for(video_name)

        n = summary.get("total_frames", len(frames))
        src = f"{len(frames)} кадров" if frames else "только summary"
        print(f"  ✓ {video_name}: {n} кадров ({src})")

        records.append({
            "name":    video_name,
            "summary": summary,
            "frames":  frames,
        })

    return records


def get_val(d, key, sub, default=0.0):
    """Безопасное извлечение d[key][sub]."""
    try:
        return float(d[key][sub])
    except (KeyError, TypeError):
        return default


# ─── Лист 1: Сводная таблица ─────────────────────────────

def build_sheet1(wb, records):
    ws = wb.active
    ws.title = "1. Сводная таблица"
    ws.sheet_view.showGridLines = False

    # ── Заголовок ──
    ws.merge_cells("A1:T1")
    c = ws["A1"]
    c.value     = "Сводная таблица результатов анализа распределения шихты по видеозаписям"
    c.font      = Font(name="Arial", size=12, bold=True, color=CLR_WHITE)
    c.fill      = fill(CLR_HEADER1)
    c.alignment = center()

    # ── Группы колонок (строка 2) ──
    groups = [
        (1,  3,  "Видеозапись",              CLR_HEADER1),
        (4,  7,  "Левая часть пода, %",       CLR_HEADER2),
        (8,  11, "Правая часть пода, %",      CLR_HEADER2),
        (12, 14, "Зона 1 — дальняя, %",       "2E86AB"),
        (15, 17, "Зона 2 — средняя, %",       "0D6E5A"),
        (18, 20, "Зона 3 — ближняя, %",       "1A5276"),
        (21, 24, "Общая площадь шихты, пикс²","455A64"),
    ]
    for c1, c2, txt, col in groups:
        ws.merge_cells(
            start_row=2, start_column=c1, end_row=2, end_column=c2
        )
        set_header(ws, 2, c1, txt, color=col, size=9)

    # ── Подзаголовки колонок (строка 3) ──
    sub_headers = [
        "№", "Видео", "Кадров",
        "Среднее", "σ", "Min", "Max",
        "Среднее", "σ", "Min", "Max",
        "Среднее", "σ", "Min",
        "Среднее", "σ", "Min",
        "Среднее", "σ", "Min",
        "Среднее", "σ", "Min", "Max",
    ]
    for col, hdr in enumerate(sub_headers, 1):
        set_header(ws, 3, col, hdr, color="34495E", size=9)

    # ── Данные ──
    for i, rec in enumerate(records):
        row = 4 + i
        s   = rec["summary"]
        bg  = CLR_ROW_ODD if i % 2 == 0 else CLR_ROW_EVN
        n   = f"00.00%"

        def d(col, val, fmt=None): return set_data(ws, row, col, val, bg=bg, fmt=fmt)

        d(1,  i + 1)
        d(2,  rec["name"])
        d(3,  s.get("total_frames", 0))

        # Левая часть
        d(4,  get_val(s, "left", "mean"),   "0.00")
        d(5,  get_val(s, "left", "std"),    "0.00")
        d(6,  get_val(s, "left", "min"),    "0.00")
        d(7,  get_val(s, "left", "max"),    "0.00")

        # Правая часть
        d(8,  get_val(s, "right", "mean"),  "0.00")
        d(9,  get_val(s, "right", "std"),   "0.00")
        d(10, get_val(s, "right", "min"),   "0.00")
        d(11, get_val(s, "right", "max"),   "0.00")

        # Зоны
        d(12, get_val(s, "zone1", "mean"),  "0.00")
        d(13, get_val(s, "zone1", "std"),   "0.00")
        d(14, get_val(s, "zone1", "min"),   "0.00")

        d(15, get_val(s, "zone2", "mean"),  "0.00")
        d(16, get_val(s, "zone2", "std"),   "0.00")
        d(17, get_val(s, "zone2", "min"),   "0.00")

        d(18, get_val(s, "zone3", "mean"),  "0.00")
        d(19, get_val(s, "zone3", "std"),   "0.00")
        d(20, get_val(s, "zone3", "min"),   "0.00")

        # Площадь
        d(21, get_val(s, "total_area", "mean"),   "#,##0")
        d(22, get_val(s, "total_area", "std"),    "#,##0")
        d(23, get_val(s, "total_area", "min"),    "#,##0")
        d(24, get_val(s, "total_area", "max"),    "#,##0")

    # ── Строка «Среднее по всем видео» ──
    if records:
        last_data = 3 + len(records)
        row_avg   = last_data + 1

        ws.merge_cells(
            start_row=row_avg, start_column=1,
            end_row=row_avg, end_column=2
        )
        set_data(ws, row_avg, 1, "Среднее по всем видео",
                 bg=CLR_TOTAL, bold=True)
        ws.cell(row=row_avg, column=3).value = \
            f"=SUM(C4:C{last_data})"
        ws.cell(row=row_avg, column=3).fill   = fill(CLR_TOTAL)
        ws.cell(row=row_avg, column=3).border = thin_border()
        ws.cell(row=row_avg, column=3).alignment = center()

        for col in range(4, 25):
            col_l = get_column_letter(col)
            c = ws.cell(row=row_avg, column=col)
            c.value     = f"=AVERAGE({col_l}4:{col_l}{last_data})"
            c.fill      = fill(CLR_TOTAL)
            c.border    = thin_border()
            c.alignment = center()
            c.font      = cell_font(bold=True, color="0A2840")
            if col in range(4, 21):
                c.number_format = "0.00"
            else:
                c.number_format = "#,##0"

    # ── Ширины колонок ──
    widths = {1:4, 2:22, 3:8,
              4:9, 5:7, 6:7, 7:7,
              8:9, 9:7, 10:7, 11:7,
              12:9, 13:7, 14:7,
              15:9, 16:7, 17:7,
              18:9, 19:7, 20:7,
              21:10, 22:9, 23:9, 24:9}
    for col, w in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = w

    ws.row_dimensions[1].height = 24
    ws.row_dimensions[2].height = 30
    ws.row_dimensions[3].height = 28
    ws.freeze_panes = "D4"


# ─── Лист 2: Отклонения от равновесия ────────────────────

def build_sheet2(wb, records):
    ws = wb.create_sheet("2. Отклонения")
    ws.sheet_view.showGridLines = False

    # ── Заголовок ──
    ws.merge_cells("A1:O1")
    c = ws["A1"]
    c.value     = "Отклонения от равновесного состояния распределения шихты"
    c.font      = Font(name="Arial", size=12, bold=True, color=CLR_WHITE)
    c.fill      = fill(CLR_HEADER1)
    c.alignment = center()

    # ── Группы (строка 2) ──
    groups2 = [
        (1,  3,  "Видеозапись",                      CLR_HEADER1),
        (4,  6,  "Дисбаланс сторон  |Лево − Право|, %", CLR_HEADER2),
        (7,  7,  "Преобла-\nдание",                  CLR_HEADER2),
        (8,  10, "Зона 2 − Зона 1\n(средняя > дальней), %", "0D6E5A"),
        (11, 13, "Зона 2 − Зона 3\n(средняя > ближней), %", "0D6E5A"),
        (14, 16, "|Зона 1 − Зона 3|\n(дальняя vs ближняя), %", "1A5276"),
    ]
    for c1, c2, txt, col in groups2:
        ws.merge_cells(
            start_row=2, start_column=c1, end_row=2, end_column=c2
        )
        set_header(ws, 2, c1, txt, color=col, size=9)

    # ── Подзаголовки (строка 3) ──
    sub2 = [
        "№", "Видео", "Кадров",
        "Среднее", "σ", "Max",
        "Сторона",
        "Среднее", "σ", "Min",
        "Среднее", "σ", "Min",
        "Среднее", "σ", "Max",
    ]
    for col, hdr in enumerate(sub2, 1):
        set_header(ws, 3, col, hdr, color="34495E", size=9)

    # ── Данные ──
    for i, rec in enumerate(records):
        row  = 4 + i
        bg   = CLR_ROW_ODD if i % 2 == 0 else CLR_ROW_EVN
        s    = rec["summary"]
        frms = rec["frames"]

        def d(col, val, fmt=None, bold=False):
            return set_data(ws, row, col, val, bg=bg, fmt=fmt, bold=bold)

        d(1, i + 1)
        d(2, rec["name"])
        d(3, s.get("total_frames", len(frms)))

        if frms:
            lr_abs  = [abs(f.get("left_percent", 50) - f.get("right_percent", 50))
                       for f in frms]
            z2z1    = [f.get("zone2_percent", 0) - f.get("zone1_percent", 0)
                       for f in frms]
            z2z3    = [f.get("zone2_percent", 0) - f.get("zone3_percent", 0)
                       for f in frms]
            z1z3abs = [abs(f.get("zone1_percent", 0) - f.get("zone3_percent", 0))
                       for f in frms]

            mean_l  = get_val(s, "left",  "mean")
            mean_r  = get_val(s, "right", "mean")
            dominant = "Левая" if mean_l > mean_r else ("Правая" if mean_r > mean_l else "Равно")

            d(4,  round(float(np.mean(lr_abs)),  2), "0.00")
            d(5,  round(float(np.std(lr_abs)),   2), "0.00")
            d(6,  round(float(np.max(lr_abs)),   2), "0.00")
            d(7,  dominant)
            d(8,  round(float(np.mean(z2z1)),    2), "0.00")
            d(9,  round(float(np.std(z2z1)),     2), "0.00")
            d(10, round(float(np.min(z2z1)),     2), "0.00")
            d(11, round(float(np.mean(z2z3)),    2), "0.00")
            d(12, round(float(np.std(z2z3)),     2), "0.00")
            d(13, round(float(np.min(z2z3)),     2), "0.00")
            d(14, round(float(np.mean(z1z3abs)), 2), "0.00")
            d(15, round(float(np.std(z1z3abs)),  2), "0.00")
            d(16, round(float(np.max(z1z3abs)),  2), "0.00")
        else:
            # Если нет покадровых данных — приблизительно из summary
            ml = get_val(s, "left",  "mean")
            mr = get_val(s, "right", "mean")
            d(4, round(abs(ml - mr), 2), "0.00")
            d(7, "Левая" if ml > mr else ("Правая" if mr > ml else "Равно"))
            m1 = get_val(s, "zone1", "mean")
            m2 = get_val(s, "zone2", "mean")
            m3 = get_val(s, "zone3", "mean")
            d(8,  round(m2 - m1, 2), "0.00")
            d(11, round(m2 - m3, 2), "0.00")
            d(14, round(abs(m1 - m3), 2), "0.00")

    # ── Строка «Среднее» ──
    if records:
        last_data = 3 + len(records)
        row_avg   = last_data + 1
        ws.merge_cells(
            start_row=row_avg, start_column=1,
            end_row=row_avg, end_column=2
        )
        set_data(ws, row_avg, 1, "Среднее по всем видео",
                 bg=CLR_TOTAL, bold=True)

        for col in [4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16]:
            col_l = get_column_letter(col)
            c = ws.cell(row=row_avg, column=col)
            c.value          = f"=AVERAGE({col_l}4:{col_l}{last_data})"
            c.fill           = fill(CLR_TOTAL)
            c.border         = thin_border()
            c.alignment      = center()
            c.font           = cell_font(bold=True, color="0A2840")
            c.number_format  = "0.00"

    # ── Примечания ──
    note_row = 4 + len(records) + 3
    ws.merge_cells(
        start_row=note_row, start_column=1,
        end_row=note_row, end_column=16
    )
    note = ws.cell(row=note_row, column=1,
                   value="Примечания:  "
                         "σ — стандартное отклонение (характеризует стабильность показателя по кадрам);  "
                         "Зона 1 — дальняя от камеры (0–30%);  "
                         "Зона 2 — средняя (30–70%);  "
                         "Зона 3 — ближняя к камере (70–100%);  "
                         "Отрицательные значения Зона2−Зона1 / Зона2−Зона3 означают, "
                         "что средняя зона заполнена меньше соответствующей.")
    note.font      = Font(name="Arial", size=8, italic=True, color="456A85")
    note.alignment = Alignment(horizontal="left", vertical="center",
                               wrap_text=True)
    ws.row_dimensions[note_row].height = 45

    # ── Ширины ──
    widths2 = {1:4, 2:22, 3:8,
               4:10, 5:8, 6:8, 7:9,
               8:10, 9:8, 10:8,
               11:10, 12:8, 13:8,
               14:10, 15:8, 16:8}
    for col, w in widths2.items():
        ws.column_dimensions[get_column_letter(col)].width = w

    ws.row_dimensions[1].height = 24
    ws.row_dimensions[2].height = 40
    ws.row_dimensions[3].height = 28
    ws.freeze_panes = "D4"


# ─── Запуск ───────────────────────────────────────────────

def main():
    print(f"Читаю JSON из: {METRICS_DIR}")
    records = load_json_files()

    if not records:
        print("Данных нет. Убедитесь что анализ был выполнен.")
        return

    wb = Workbook()
    print("\nСтрою таблицы...")
    build_sheet1(wb, records)
    build_sheet2(wb, records)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    wb.save(OUTPUT_PATH)
    print(f"\n✓ Файл сохранён: {OUTPUT_PATH}")
    print(f"  Лист 1: Сводная таблица ({len(records)} видео)")
    print(f"  Лист 2: Отклонения от равновесного состояния")


if __name__ == "__main__":
    main()