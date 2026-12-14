"""
PHÁT HIỆN TRÁI CÂY BẰNG HỌC SÂU - MÔ HÌNH YOLO CHẠY BẰNG MÔ-ĐUN DNN CỦA OPENCV

Mô hình YOLO11 được huấn luyện trên Colab (thư viện Ultralytics), sau đó xuất sang định dạng
ONNX (models/fruit_model.onnx). Khi chạy phần mềm, mô hình được nạp và suy luận HOÀN TOÀN bằng
OpenCV: cv2.dnn.readNetFromONNX -> cv2.dnn.blobFromImage -> net.forward -> cv2.dnn.NMSBoxesBatched.
Không cần PyTorch/Ultralytics trên máy chạy phần mềm.

Nếu chưa có file .onnx mà chỉ có fruit_model.pt thì dùng tạm thư viện Ultralytics (nếu đã cài).

Quy trình suy luận bằng OpenCV:
  1. Letterbox: thu ảnh về 640x640 giữ nguyên tỉ lệ, phần thừa tô xám (114).
  2. blobFromImage: BGR -> RGB, chia 255, đổi sang tensor 1x3x640x640.
  3. net.forward(): đầu ra 1 x (4 + số_lớp) x 8400 - mỗi cột là 1 khung ứng viên:
     (cx, cy, w, h) theo pixel ảnh 640 + điểm của từng lớp.
  4. Lấy lớp có điểm cao nhất, bỏ khung có điểm < ngưỡng tin cậy.
  5. Đổi tọa độ về ảnh gốc (trừ phần đệm, chia hệ số thu nhỏ).
  6. NMS theo từng lớp (IoU > 0.5) để bỏ khung trùng.
"""
import time
from pathlib import Path

import cv2
import numpy as np

from .config import CLASS_INFO, YOLO_CONF, YOLO_IOU, YOLO_MODEL_PATH, YOLO_NAMES, YOLO_ONNX_PATH
from .detection import Detection, Result, count_labels


def _name_to_key(name):
    """Tên lớp trong mô hình (Apple, Grape...) -> khóa nội bộ (tao, nho...)."""
    n = str(name).strip().lower().replace(" ", "_")
    for key, info in CLASS_INFO.items():
        if n == key or n in info["aliases"]:
            return key
    return n


def _ultralytics_ok():
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


def yolo_status(path=None):
    """(dùng_được, thông_báo) - để giao diện biết có bật YOLO được không."""
    onnx = Path(YOLO_ONNX_PATH)
    pt = Path(path or YOLO_MODEL_PATH)
    if onnx.exists():
        return True, f"Mô hình YOLO chạy bằng OpenCV DNN: {onnx.name}"
    if pt.exists() and _ultralytics_ok():
        return True, f"Mô hình YOLO (Ultralytics): {pt.name} - nên xuất sang .onnx để chạy bằng OpenCV"
    if pt.exists():
        return False, ("Có fruit_model.pt nhưng chưa có fruit_model.onnx. Xuất bằng lệnh: "
                       "python main.py export-onnx (cần ultralytics) hoặc tải file .onnx từ Colab về models/")
    return False, "Chưa có mô hình YOLO: chép fruit_model.onnx (hoặc fruit_model.pt) vào thư mục models/"


# ============================================================================ suy luận bằng cv2.dnn
def letterbox(img, size=640, color=(114, 114, 114)):
    """Thu ảnh về size x size giữ tỉ lệ, đệm phần thừa. Trả về (ảnh, hệ số, (đệm_x, đệm_y))."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    px, py = (size - nw) / 2, (size - nh) / 2
    out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    top, bottom = int(round(py - 0.1)), int(round(py + 0.1))
    left, right = int(round(px - 0.1)), int(round(px + 0.1))
    out = cv2.copyMakeBorder(out, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return out, r, (left, top)


def decode(output, r, pad, img_shape, conf=YOLO_CONF, iou=YOLO_IOU):
    """Giải mã đầu ra YOLOv8/YOLO11 dạng (1, 4 + nc, N) -> danh sách (lớp, x, y, w, h, điểm) theo ảnh gốc."""
    pred = np.squeeze(output, 0)
    if pred.shape[0] < pred.shape[1]:                 # (4 + nc, N) -> (N, 4 + nc)
        pred = pred.T
    scores_all = pred[:, 4:]
    cls = scores_all.argmax(1)
    scores = scores_all[np.arange(len(cls)), cls]
    keep = scores >= conf
    if not keep.any():
        return []
    b, cls, scores = pred[keep, :4], cls[keep], scores[keep]
    H, W = img_shape[:2]
    x = (b[:, 0] - b[:, 2] / 2 - pad[0]) / r
    y = (b[:, 1] - b[:, 3] / 2 - pad[1]) / r
    w, h = b[:, 2] / r, b[:, 3] / r
    x1, y1 = np.clip(x, 0, W), np.clip(y, 0, H)
    x2, y2 = np.clip(x + w, 0, W), np.clip(y + h, 0, H)
    boxes = [[float(a), float(c), float(e - a), float(f - c)] for a, c, e, f in zip(x1, y1, x2, y2)]
    idx = cv2.dnn.NMSBoxesBatched(boxes, scores.astype(float).tolist(), cls.astype(int).tolist(), conf, iou)
    idx = np.array(idx).reshape(-1)
    return [(int(cls[i]), *boxes[i], float(scores[i])) for i in idx]


class YoloDetector:
    name = "yolo"

    def __init__(self, path=None):
        ok, msg = yolo_status(path)
        if not ok:
            raise RuntimeError(msg)
        self.backend = "opencv_dnn" if Path(YOLO_ONNX_PATH).exists() else "ultralytics"
        if self.backend == "opencv_dnn":
            self.net = cv2.dnn.readNetFromONNX(str(YOLO_ONNX_PATH))
            self.labels = {i: _name_to_key(n) for i, n in enumerate(YOLO_NAMES)}
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(path or YOLO_MODEL_PATH))
            names = self.model.names
            self.labels = {int(i): _name_to_key(n)
                           for i, n in (names.items() if isinstance(names, dict) else enumerate(names))}

    def _raw(self, image_bgr, conf, iou, imgsz):
        if self.backend == "opencv_dnn":
            lb, r, pad = letterbox(image_bgr, imgsz)
            blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, (imgsz, imgsz), swapRB=True, crop=False)
            self.net.setInput(blob)
            return decode(self.net.forward(), r, pad, image_bgr.shape, conf, iou)
        res = self.model.predict(image_bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
        out = []
        if res.boxes is not None and len(res.boxes):
            for (x1, y1, x2, y2), c, sc in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                               res.boxes.conf.cpu().numpy()):
                out.append((int(c), float(x1), float(y1), float(x2 - x1), float(y2 - y1), float(sc)))
        return out

    def detect(self, image_bgr, conf=YOLO_CONF, iou=YOLO_IOU, imgsz=640):
        t0 = time.perf_counter()
        dets = []
        for c, x, y, w, h, sc in self._raw(image_bgr, conf, iou, imgsz):
            x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
            dets.append(Detection(self.labels.get(c, str(c)), (x, y, w, h), (x + w / 2, y + h / 2),
                                  float(w * h), 0.0, float(sc)))
        dets.sort(key=lambda d: (d.bbox[1] // 50, d.bbox[0]))      # đánh số trên xuống, trái sang
        return Result(dets, count_labels(dets), (time.perf_counter() - t0) * 1000, "yolo", "yolo", None)


def export_onnx(pt_path=YOLO_MODEL_PATH, imgsz=640):
    """Xuất fruit_model.pt -> fruit_model.onnx (cần ultralytics + onnx; chỉ làm 1 lần)."""
    from ultralytics import YOLO
    out = YOLO(str(pt_path)).export(format="onnx", imgsz=imgsz, opset=12, simplify=True, dynamic=False)
    out = Path(out)
    if out.resolve() != Path(YOLO_ONNX_PATH).resolve():
        Path(YOLO_ONNX_PATH).write_bytes(out.read_bytes())
    _instance.clear()
    return YOLO_ONNX_PATH


_instance = {}


def get_yolo(path=None):
    """Nạp mô hình 1 lần rồi dùng lại."""
    key = str(path)
    if key not in _instance:
        _instance[key] = YoloDetector(path)
    return _instance[key]
