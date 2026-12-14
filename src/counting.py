"""
ĐẾM, THỐNG KÊ, LƯU KẾT QUẢ, LỊCH SỬ
  F04 đếm tổng số quả, F05 đếm theo từng loại, F08 lưu ảnh kết quả, F10 lịch sử xử lý ảnh
"""
import csv
from datetime import datetime
from pathlib import Path

from .config import CLASS_INFO, CLASSES, DISPLAY_CLASSES, OUTPUT_DIR, RESULTS_DIR
from .detection import draw
from .preprocessing import imwrite_unicode

STATS_CSV = RESULTS_DIR / "statistics.csv"
STATS_HEADER = ["thoi_gian", "anh", "phuong_phap", "phan_loai"] + DISPLAY_CLASSES + ["tong", "ms"]


def count_by_class(result):
    """F04 + F05: số lượng từng loại + tổng."""
    counts = {k: result.counts.get(k, 0) for k in DISPLAY_CLASSES}
    return counts, sum(counts.values())


def statistics_table(result):
    """Bảng thống kê [(tên loại, số lượng, tỉ lệ %)] + dòng tổng."""
    counts, total = count_by_class(result)
    keys = CLASSES + [k for k in DISPLAY_CLASSES if k not in CLASSES and counts[k]]   # nhãn ngoài 6 lớp (nếu có) chỉ hiện khi xuất hiện
    rows = [(CLASS_INFO[k]["vi"], counts[k], (100.0 * counts[k] / total) if total else 0.0) for k in keys]
    rows.append(("Tổng", total, 100.0 if total else 0.0))
    return rows


def format_table(result):
    lines = [f"{'Loại quả':<10}{'Số lượng':>10}{'Tỉ lệ':>10}", "-" * 30]
    for name, n, pct in statistics_table(result):
        lines.append(f"{name:<10}{n:>10}{pct:>9.1f}%")
    return "\n".join(lines)


def append_statistics(image_name, result, csv_path=STATS_CSV):
    """Ghi thêm 1 dòng thống kê vào results/statistics.csv."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():                     # file của phiên bản cũ (ít cột hơn) -> cất sang file khác
        with open(csv_path, encoding="utf-8-sig") as fh:
            if fh.readline().strip() != ",".join(STATS_HEADER):
                csv_path.replace(csv_path.with_name(csv_path.stem + "_cu.csv"))
    new = not csv_path.exists()
    counts, total = count_by_class(result)
    with open(csv_path, "a", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(STATS_HEADER)
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), image_name, result.method, result.classifier]
                   + [counts[k] for k in DISPLAY_CLASSES] + [total, f"{result.time_ms:.1f}"])


def save_result(image_bgr, result, image_name, out_dir=OUTPUT_DIR):
    """F08: lưu ảnh đã nhận diện vào images/output/ và thống kê vào results/statistics.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_name).stem
    out_path = out_dir / f"{stem}_ket_qua.jpg"
    imwrite_unicode(out_path, draw(image_bgr, result))
    append_statistics(image_name, result)
    return out_path


# ============================================================================ F10: lịch sử
HISTORY_CSV = RESULTS_DIR / "history.csv"
HISTORY_DIR = RESULTS_DIR / "history"
HISTORY_HEADER = ["thoi_gian", "anh", "nguon", "bo_nhan_dien", "chi_tiet"] + DISPLAY_CLASSES + ["tong", "ms", "anh_ket_qua"]


def log_history(image_bgr, result, image_name, source_path=None, vis=None):
    """Mỗi lần nhận diện: lưu ảnh kết quả thu nhỏ vào results/history/ và ghi 1 dòng vào results/history.csv."""
    import cv2
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    vis = draw(image_bgr, result) if vis is None else vis
    s = min(1.0, 900 / max(vis.shape[:2]))
    if s < 1:
        vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = HISTORY_DIR / f"{now.strftime('%Y%m%d_%H%M%S_%f')[:-3]}_{Path(image_name).stem[:40]}.jpg"
    imwrite_unicode(out, vis)
    engine = "yolo" if result.method == "yolo" else "opencv"
    detail = "" if engine == "yolo" else f"{result.method} + {result.classifier}"
    counts, total = count_by_class(result)
    new = not HISTORY_CSV.exists()
    with open(HISTORY_CSV, "a", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(HISTORY_HEADER)
        w.writerow([now.strftime("%Y-%m-%d %H:%M:%S"), image_name, str(source_path or "webcam"), engine, detail]
                   + [counts[k] for k in DISPLAY_CLASSES] + [total, f"{result.time_ms:.0f}", str(out)])
    return out


def read_history(limit=500):
    """Danh sách các lần xử lý, mới nhất trước."""
    if not HISTORY_CSV.exists():
        return []
    with open(HISTORY_CSV, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return rows[::-1][:limit]


def clear_history():
    """Xóa lịch sử (file csv và ảnh thu nhỏ)."""
    import shutil
    if HISTORY_CSV.exists():
        HISTORY_CSV.unlink()
    shutil.rmtree(HISTORY_DIR, ignore_errors=True)
