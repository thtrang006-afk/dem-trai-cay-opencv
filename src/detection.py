"""
PHÁT HIỆN & PHÂN LOẠI TRÁI CÂY  (CN04, CN05, CN07)

Quy trình detect():
  1. Tiền xử lý + mặt nạ màu (preprocessing.py)
  2. Với mỗi vùng liên thông: trích đặc trưng -> phân loại. Vùng là CHUỐI thì giữ nguyên
     (chuối dài, không được tách).
  3. Các vùng còn lại có thể là nhiều quả tròn dính nhau -> tách bằng 1 trong 3 phương pháp:
       contour   : không tách, mỗi vùng = 1 quả (baseline)
       watershed : distance transform + cực đại cục bộ làm marker + cv2.watershed
       hough     : cv2.HoughCircles
  4. Mỗi mảnh sau khi tách: lọc diện tích / độ tròn -> phân loại vào 6 lớp của config.CLASSES
     (tao, chuoi, nho, cam, dua, dua_hau), hoặc "khong_phai_qua" thì bỏ

Bộ phân loại (CN05):
  - "svm" : cv2.ml.SVM (kernel RBF) học từ dataset/train, lưu ở models/fruit_model.yml
  - "luat": luật màu + hình dạng, dùng khi chưa có mô hình (và làm mốc so sánh)
Đặc trưng mỗi vùng (28 chiều): histogram H 18 bin, trung bình + độ lệch chuẩn của S và V,
  độ tròn, tỉ lệ cạnh ngắn/dài (minAreaRect), độ đặc (solidity), độ phủ khung (extent),
  độ sần bề mặt (Laplacian), kích thước tương đối.
"""
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import (ACTIVE_COLORS, ALL_LABELS, CLASS_INFO, COLOR_RANGES, DISPLAY_CLASSES, ENGINES, METHODS,
                     MODEL_PATH, NEG_LABEL, PARAMS, YOLO_CONF)
from .preprocessing import foreground_mask, color_mask, fruit_mask, preprocess, object_mask


@dataclass
class Detection:
    label: str           # 1 trong 6 lớp config.CLASSES: tao / chuoi / nho / cam / dua / dua_hau
    bbox: tuple          # (x, y, w, h) theo tọa độ ảnh GỐC
    center: tuple
    area: float
    circularity: float = 0.0
    score: float = 1.0   # độ tin cậy (YOLO); phương pháp truyền thống luôn = 1


@dataclass
class Result:
    detections: list
    counts: dict                      # {loại: số lượng}
    time_ms: float
    method: str
    classifier: str
    mask: np.ndarray = field(default=None, repr=False)   # mặt nạ (ảnh đã resize)

    @property
    def total(self):
        return sum(self.counts.values())


# ============================================================================ đặc trưng
N_HBINS = 18
# vị trí các đặc trưng sau histogram H (để luật phân loại đọc đúng chỗ)
FI = {"s_mean": 18, "v_mean": 19, "s_std": 20, "v_std": 21,
      "circ": 22, "aspect": 23, "solidity": 24, "extent": 25, "texture": 26, "rel_area": 27}
N_FEAT = 28


def shape_props(reg):
    """reg: ảnh nhị phân 1 vùng. Trả về contour lớn nhất và các đặc trưng hình dạng."""
    cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area <= 0:
        return None
    per = cv2.arcLength(c, True)
    circ = min(1.0, 4 * np.pi * area / (per * per)) if per > 0 else 0.0
    hull_area = cv2.contourArea(cv2.convexHull(c))
    solidity = area / hull_area if hull_area > 0 else 0.0
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    aspect = min(rw, rh) / max(rw, rh) if max(rw, rh) > 0 else 0.0
    x, y, w, h = cv2.boundingRect(c)
    extent = area / float(w * h) if w * h else 0.0
    return c, area, circ, aspect, solidity, extent, (x, y, w, h)


def region_features(hsv, reg, off):
    """hsv: ảnh HSV (đã resize); reg: mặt nạ vùng đã cắt; off: (x0, y0) vị trí vùng cắt."""
    x0, y0 = off
    h, w = reg.shape
    px = hsv[y0:y0 + h, x0:x0 + w][reg > 0]
    sp = shape_props(reg)
    if sp is None or len(px) < 10:
        return None, sp
    hist = np.bincount((px[:, 0].astype(np.int32) * N_HBINS) // 180, minlength=N_HBINS)[:N_HBINS]
    hist = hist / max(1, hist.sum())
    s = px[:, 1].astype(np.float32) / 255.0
    v = px[:, 2].astype(np.float32) / 255.0
    _, area, circ, aspect, solidity, extent, _ = sp
    # kết cấu bề mặt: độ lớn trung bình của Laplacian kênh sáng V (vỏ dứa sần, dưa hấu có sọc -> lớn)
    vcrop = hsv[y0:y0 + h, x0:x0 + w, 2]
    lap = np.abs(cv2.Laplacian(vcrop, cv2.CV_32F, ksize=3))[reg > 0]
    texture = min(1.0, float(lap.mean()) / 40.0)
    rel_area = float(np.sqrt(area / float(hsv.shape[0] * hsv.shape[1])))      # kích thước tương đối
    f = np.concatenate([hist, [s.mean(), v.mean(), s.std(), v.std()],
                        [circ, aspect, solidity, extent], [texture, rel_area]])
    return f.astype(np.float32), sp


# ============================================================================ bộ phân loại
class RuleClassifier:
    """Phân loại bằng LUẬT (không học), dựa trên tỉ lệ sắc màu trong vùng + độ sáng + hình dạng + độ sần.
    Thứ tự xét (dừng ở luật đầu tiên thỏa):
      1. Tối (V trung bình < 0,34) hoặc phần lớn màu tím, hoặc đỏ thuần (> 90%), hơi tối (V < 0,52) mà độ
         sáng rất đều (độ lệch chuẩn V < 0,15: quả nho nhỏ, bóng, không có vùng sáng tối như táo)  -> NHO
      2. Phần lớn màu xanh lá: sần/sọc hoặc rất to -> DƯA HẤU; dạng chùm -> NHO (xanh); còn lại -> TÁO (xanh)
      3. Vỏ sần (độ sần > 0,45) và màu nhạt (S trung bình < 0,5)  -> DỨA
      4. Nhiều màu vàng (> 35%) và dài/cong (tỉ lệ cạnh < 0,65 hoặc độ đặc < 0,9) -> CHUỐI
      5. Còn lại (đỏ/cam): ít màu cam thuần (< 38%), hoặc có vệt vàng (> 0,5%) mà không quá sáng (V < 0,7)
         -> TÁO; ngược lại -> CAM (vỏ cam thật đều màu cam, rất sáng)
    Các ngưỡng được chọn trên TẬP TRAIN: tập dễ (dataset/de6/train) + 192 ảnh thật nền trắng
    (dataset/train/tai_ve), cân bằng giữa hai loại ảnh; không dùng tập test."""
    name = "luat"
    V_DARK, PURPLE_MIN, RED_PURE, V_EVEN, V_GRAPE = 0.34, 0.5, 0.90, 0.15, 0.52
    GREEN_MIN, T_TEX_GREEN, T_BIG = 0.5, 0.40, 0.75
    T_TEX, S_PALE = 0.45, 0.50
    YELLOW_MIN, BANANA_ASPECT, BANANA_SOLID = 0.35, 0.65, 0.90
    ORANGE_MAX_APPLE, YELLOW_APPLE, V_BRIGHT = 0.38, 0.005, 0.70

    @staticmethod
    def _share(hist, lo, hi):
        """Tỉ lệ điểm ảnh có sắc màu H trong [lo, hi) (H của OpenCV: 0-179)."""
        mids = (np.arange(N_HBINS) + 0.5) * 180 / N_HBINS
        return float(hist[(mids >= lo) & (mids < hi)].sum())

    def predict(self, feats):
        out = []
        for f in feats:
            h = f[:N_HBINS]
            red = self._share(h, 0, 10) + self._share(h, 160, 180)
            orange, yellow = self._share(h, 10, 20), self._share(h, 20, 30)
            green, purple = self._share(h, 30, 90), self._share(h, 110, 160)
            aspect, solidity = f[FI["aspect"]], f[FI["solidity"]]
            texture, big = f[FI["texture"]], f[FI["rel_area"]]
            s_mean, v_mean = f[FI["s_mean"]], f[FI["v_mean"]]
            v_std = f[FI["v_std"]]
            if v_mean < self.V_DARK or purple > self.PURPLE_MIN or (red > self.RED_PURE and v_std < self.V_EVEN
                                                                         and v_mean < self.V_GRAPE):
                out.append("nho")
            elif green > self.GREEN_MIN:
                if texture > self.T_TEX_GREEN or big > self.T_BIG:
                    out.append("dua_hau")
                elif solidity < 0.85:
                    out.append("nho")
                else:
                    out.append("tao")
            elif texture > self.T_TEX and s_mean < self.S_PALE:
                out.append("dua")
            elif yellow > self.YELLOW_MIN and (aspect < self.BANANA_ASPECT or solidity < self.BANANA_SOLID):
                out.append("chuoi")
            elif orange < self.ORANGE_MAX_APPLE or (yellow > self.YELLOW_APPLE and v_mean < self.V_BRIGHT):
                out.append("tao")
            else:
                out.append("cam")
        return out


ML_MISSING_MSG = ("Bản OpenCV đang cài không có module cv2.ml (OpenCV 5 đã chuyển module này sang gói contrib).\n"
                  "Cài lại bằng:  python -m pip uninstall -y opencv-python\n"
                  "               python -m pip install opencv-contrib-python")


def has_ml():
    # Một số bản OpenCV (vd. 5.x bản thường) có cv2.ml nhưng rỗng -> phải kiểm tra đúng hàm SVM_create
    return hasattr(cv2, "ml") and hasattr(cv2.ml, "SVM_create")


class SVMClassifier:
    """Bộ phân loại SVM của OpenCV (cv2.ml). Lưu / đọc qua chuỗi để hỗ trợ đường dẫn tiếng Việt."""
    name = "svm"

    def __init__(self, svm=None):
        self.svm = svm

    @classmethod
    def load(cls, path=MODEL_PATH):
        path = Path(path)
        if not path.exists() or not has_ml():
            return None
        text = path.read_text(encoding="utf-8")
        fs = cv2.FileStorage(text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        svm = cv2.ml.SVM_create()
        svm.read(fs.getNode("opencv_ml_svm"))
        fs.release()
        if not svm.isTrained() or svm.getVarCount() != N_FEAT:
            return None            # mô hình cũ (khác số đặc trưng / số lớp) -> dùng luật, cần huấn luyện lại
        return cls(svm)

    def save(self, path=MODEL_PATH):
        fs = cv2.FileStorage(".yml", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY)
        self.svm.write(fs, "opencv_ml_svm")
        text = fs.releaseAndGetString()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")

    @classmethod
    def train(cls, X, y, k_fold=5):
        """y: chỉ số lớp trong ALL_LABELS. trainAuto tự chọn C, gamma bằng k-fold cross validation."""
        if not has_ml():
            raise RuntimeError(ML_MISSING_MSG)
        svm = cv2.ml.SVM_create()
        svm.setType(cv2.ml.SVM_C_SVC)
        svm.setKernel(cv2.ml.SVM_RBF)
        svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 2000, 1e-6))
        svm.trainAuto(np.asarray(X, np.float32), cv2.ml.ROW_SAMPLE, np.asarray(y, np.int32), kFold=k_fold)
        return cls(svm)

    def predict(self, feats):
        if len(feats) == 0:
            return []
        _, res = self.svm.predict(np.asarray(feats, np.float32))
        return [ALL_LABELS[int(r)] for r in res.ravel()]


_cache = {}


def get_classifier(kind="svm"):
    """kind = 'svm' (nếu chưa có models/fruit_model.yml thì tự dùng 'luat') hoặc 'luat'."""
    if kind == "svm":
        if "svm" not in _cache or _cache["svm"] is None:
            _cache["svm"] = SVMClassifier.load()
        if _cache["svm"] is not None:
            return _cache["svm"]
    return RuleClassifier()


def reload_model():
    _cache.pop("svm", None)


# ============================================================================ tách vùng
def label_regions(labels, mask=None):
    """Từ ảnh nhãn -> danh sách (mặt nạ vùng đã cắt theo khung bao, (x0, y0))."""
    lab = labels.copy()
    if mask is not None:
        lab[mask == 0] = 0
    lab[lab < 0] = 0
    ids = np.unique(lab)
    ids = ids[ids > 0]
    out = []
    if not len(ids):
        return out
    ys, xs = np.nonzero(lab)
    v = lab[ys, xs]
    order = np.argsort(v, kind="stable")
    v, ys, xs = v[order], ys[order], xs[order]
    starts = np.searchsorted(v, ids)
    ends = np.searchsorted(v, ids, side="right")
    for i, a, b in zip(ids, starts, ends):
        y0, y1, x0, x1 = ys[a:b].min(), ys[a:b].max() + 1, xs[a:b].min(), xs[a:b].max() + 1
        out.append(((lab[y0:y1, x0:x1] == i).astype(np.uint8) * 255, (int(x0), int(y0))))
    return out


def distance_map(mask):
    """distanceTransform tính khoảng cách tới điểm nền gần nhất. Nếu quả phủ kín ảnh (ảnh chụp
    cận cả rổ táo) thì không có điểm nền nào -> giá trị vô cùng lớn. Vì vậy coi viền ảnh là nền:
    thêm 1 pixel đen quanh ảnh trước khi tính rồi cắt bỏ."""
    pad = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]


def estimate_radius(mask, dist=None):
    """Bán kính quả điển hình = trung vị giá trị lớn nhất của distance transform ở mỗi vùng."""
    if dist is None:
        dist = distance_map(mask)
    n, labels = cv2.connectedComponents(mask)
    if n <= 1:
        return 0.0
    mx = np.zeros(n, np.float32)
    np.maximum.at(mx, labels.ravel(), dist.ravel())
    vals = [float(m) for m in mx[1:] if m >= 2]
    return float(np.median(vals)) if vals else 0.0


def split_contour(mask):
    _, labels = cv2.connectedComponents(mask)
    return label_regions(labels)


def split_watershed(mask, p):
    """Tách từng vùng liên thông riêng. Với mỗi vùng: R = giá trị lớn nhất của distance transform
    (bán kính quả lớn nhất trong vùng). Marker = cực đại cục bộ trong cửa sổ ~1,4R và cao hơn
    peak_ratio * R -> quả to không bị cắt vụn, cụm quả nhỏ vẫn tách được."""
    out = []
    for reg, (x0, y0) in split_contour(mask):
        out += [(r_, (x0 + ox, y0 + oy)) for r_, (ox, oy) in _watershed_one(reg, p)]
    return out


def _watershed_one(mask, p):
    dist = distance_map(mask)
    R = float(dist.max())
    if R < 2 or not np.isfinite(R):
        return [(mask, (0, 0))]
    half = int(float(p["peak_window"]) * R + 0.5)
    win = int(min(501, max(3, 2 * half + 1)))          # kích thước cửa sổ: số nguyên lẻ
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win))
    dil = cv2.dilate(dist, kernel)
    peaks = ((dist >= dil - 1e-6) & (dist > p["peak_ratio"] * R)).astype(np.uint8) * 255
    peaks = cv2.dilate(peaks, np.ones((3, 3), np.uint8))
    n_peaks, markers = cv2.connectedComponents(peaks)
    if n_peaks <= 2:                                  # chỉ 1 tâm -> 1 quả
        return [(mask, (0, 0))]
    markers = markers + 1                     # nền = 1, marker = 2..n
    markers[(mask > 0) & (peaks == 0)] = 0    # vùng chưa biết -> watershed quyết định
    # Chạy trên ảnh "phẳng" (quả = 200, nền = 0): bên trong quả không có biên (vết sáng, bóng),
    # các marker loang đều và gặp nhau ở chỗ thắt giữa hai quả.
    flat = cv2.cvtColor(np.where(mask > 0, 200, 0).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(flat, markers.astype(np.int32))
    markers[markers == 1] = 0
    return label_regions(markers, mask)


def split_hough(mask, img):
    r = estimate_radius(mask)
    if r <= 0 or not np.isfinite(r):
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_and(gray, gray, mask=cv2.dilate(mask, np.ones((5, 5), np.uint8)))
    gray = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=1.2 * r,
                               param1=100, param2=18,
                               minRadius=int(max(3, int(0.6 * r))), maxRadius=int(1.4 * r) + 1)
    out = []
    if circles is None:
        return out
    H, W = mask.shape
    for x, y, rad in np.round(circles[0]).astype(int):
        if 0 <= y < H and 0 <= x < W and mask[y, x] > 0:
            x0, y0 = max(0, x - rad), max(0, y - rad)
            x1, y1 = min(W, x + rad + 1), min(H, y + rad + 1)
            reg = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.circle(reg, (x - x0, y - y0), rad, 255, -1)
            reg = cv2.bitwise_and(reg, mask[y0:y1, x0:x1])
            if reg.any():
                out.append((reg, (int(x0), int(y0))))
    return out


# ============================================================================ phát hiện
def find_candidates(image_bgr, method="watershed", classifier=None, p=None):
    """Trả về (danh sách ứng viên, scale, mặt nạ hợp, hsv). Mỗi ứng viên là dict:
       feat, label (dự đoán), bbox_small, area_small, circ, stage ('vung' | 'manh').
    Vùng liên thông có 1 màu chủ đạo (>= 70% điểm ảnh) được giữ nguyên (táo đỏ có vệt vàng vẫn là
    1 vùng). Vùng gồm nhiều quả KHÁC MÀU chạm nhau (chuối vàng + táo xanh + cam) được tách theo
    từng dải màu. Sau đó mới tách các quả cùng màu dính nhau bằng watershed / Hough."""
    p = dict(PARAMS, **(p or {}))
    clf = classifier or get_classifier("svm")
    img, s = preprocess(image_bgr, p)
    min_area = p["min_area_frac"] * img.shape[0] * img.shape[1]
    fg, hsv = object_mask(img, p)
    if fg is not None:                                    # nền trắng / nền trơn: tách tiền cảnh rồi phân loại từng vùng
        cands = _candidates_one_color(img, hsv, fg, method, clf, p, min_area) if fg.any() else []
        good = [c for c in cands if c["label"] != NEG_LABEL]
        if good:
            amax = max(c["area_small"] for c in good)
            cands = [c for c in cands if c["area_small"] >= p["rel_max_min_plain"] * amax]
        return cands, s, fg, hsv
    union, hsv = fruit_mask(img, p)                       # mặt nạ hợp mọi dải màu
    color_px = {c: color_mask(hsv, COLOR_RANGES[c]) > 0 for c in ACTIVE_COLORS}
    color_cl = {c: fruit_mask(img, p, [c])[0] > 0 for c in ACTIVE_COLORS}
    work = {c: np.zeros_like(union) for c in ACTIVE_COLORS}
    n, labels = cv2.connectedComponents(union)
    for i in range(1, n):
        comp = labels == i
        frac = {c: np.count_nonzero(comp & color_px[c]) for c in ACTIVE_COLORS}
        tot = max(1, sum(frac.values()))
        dom = max(frac, key=frac.get)
        if frac[dom] / tot >= p["dominant_frac"]:
            work[dom][comp] = 255                          # 1 màu chủ đạo: giữ nguyên cả vùng
        else:                                              # nhiều quả khác màu chạm nhau: tách theo màu
            for c in ACTIVE_COLORS:
                work[c][comp & color_cl[c]] = 255
    cands = []
    for c in ACTIVE_COLORS:
        if work[c].any():
            cands += _candidates_one_color(img, hsv, work[c], method, clf, p, min_area)
    cands = _suppress_overlaps(cands)
    # mảnh vụn: nhỏ hơn rel_max_min lần vùng lớn nhất trong ảnh thì bỏ
    good = [c for c in cands if c["label"] != NEG_LABEL]
    if good:
        amax = max(c["area_small"] for c in good)
        cands = [c for c in cands if c["area_small"] >= p["rel_max_min"] * amax]
    return cands, s, union, hsv


def _candidates_one_color(img, hsv, mask, method, clf, p, min_area):
    # --- bước 1: phân loại từng vùng liên thông, giữ nguyên các vùng là chuối
    feats, infos = [], []
    for reg, off in split_contour(mask):
        f, sp = region_features(hsv, reg, off)
        if f is not None and sp[1] >= min_area * 0.5:
            feats.append(f)
            infos.append((reg, off, sp))
    labels = clf.predict(feats)
    cands, rest, single = [], np.zeros_like(mask), []
    for f, (reg, off, sp), lab in zip(feats, infos, labels):
        x0, y0 = off
        if lab == "chuoi" and sp[1] >= min_area and _round_pieces(reg, p):
            rest[y0:y0 + reg.shape[0], x0:x0 + reg.shape[1]] |= reg   # 2+ quả tròn (cam) dính nhau, không phải nải chuối
        elif lab == "chuoi" and sp[1] >= min_area:
            cands.append(_cand(f, lab, sp, off, "vung"))
        elif (method != "contour" and sp[3] >= p["single_aspect"] and sp[4] >= p["single_solidity"]
              and sp[1] < p["single_max_frac"] * mask.size):
            single.append((reg, off))          # vùng lồi, gần tròn -> 1 quả, không cần tách
        else:
            h, w = reg.shape
            rest[y0:y0 + h, x0:x0 + w] |= reg

    # --- bước 2: tách các vùng còn lại (quả tròn dính nhau)
    if method == "watershed":
        pieces = split_watershed(rest, p)
    elif method == "hough":
        pieces = split_hough(rest, img)
    else:
        pieces = split_contour(rest)
    pieces = single + pieces

    pf, pinfo = [], []
    for reg, off in pieces:
        f, sp = region_features(hsv, reg, off)
        if f is None or sp[1] < min_area or sp[2] < p["min_circularity"]:
            continue
        pf.append(f)
        pinfo.append((sp, off))
    plabels = clf.predict(pf)
    piece_cands = [_cand(f, lab, sp, off, "manh") for f, (sp, off), lab in zip(pf, pinfo, plabels)]
    # loại mảnh vụn nhỏ hơn nhiều so với kích thước trung vị
    if len(piece_cands) >= 3:
        med = float(np.median([c["area_small"] for c in piece_cands]))
        piece_cands = [c for c in piece_cands if c["area_small"] >= p["rel_area_min"] * med]
    return cands + piece_cands


def _round_pieces(reg, p):
    """Vùng bị phân loại là chuối nhưng thực ra là 2+ quả tròn chạm nhau (2 quả cam vàng):
    tách thử bằng watershed; nếu được >= 2 mảnh và mảnh nào cũng tròn, đặc (độ tròn >= 0,7,
    tỉ lệ cạnh >= 0,75, độ đặc >= 0,9) thì trả về True. Nải chuối tách ra các mảnh dài, cong nên không thỏa."""
    pieces = _watershed_one(reg, p)
    if len(pieces) < 2:
        return False
    for r_, _ in pieces:
        sp = shape_props(r_)
        if sp is None or sp[2] < 0.7 or sp[3] < 0.75 or sp[4] < 0.9:
            return False
    return True


def _suppress_overlaps(cands, thr=0.6):
    """Một quả có thể sinh ứng viên ở 2 dải màu (táo đỏ có vệt vàng). Ứng viên nằm phần lớn
    (> 60% diện tích khung) trong khung của ứng viên lớn hơn thì bị bỏ."""
    keep = []
    for c in sorted(cands, key=lambda c: -c["area_small"]):
        x, y, w, h = c["bbox_small"]
        dup = False
        for k in keep:
            if k["label"] == NEG_LABEL:
                continue
            X, Y, W, H = k["bbox_small"]
            ix = max(0, min(x + w, X + W) - max(x, X))
            iy = max(0, min(y + h, Y + H) - max(y, Y))
            if ix * iy > thr * w * h:
                dup = True
                break
        if not dup:
            keep.append(c)
    return keep


def _cand(f, lab, sp, off, stage):
    _, area, circ, _, _, _, (x, y, w, h) = sp
    x0, y0 = off
    return {"feat": f, "label": lab, "bbox_small": (x + x0, y + y0, w, h), "area_small": area,
            "circ": circ, "stage": stage}


def detect(image_bgr, method="watershed", classifier="luat", p=None):
    """CN04 + CN05: phát hiện vị trí và loại của từng quả. Trả về Result."""
    if method not in METHODS:
        raise ValueError(f"method phải thuộc {METHODS}")
    clf = classifier if hasattr(classifier, "predict") else get_classifier(classifier)
    t0 = time.perf_counter()
    cands, s, mask, _ = find_candidates(image_bgr, method, clf, p)
    dets = []
    for c in cands:
        if c["label"] == NEG_LABEL:
            continue
        x, y, w, h = c["bbox_small"]
        dets.append(Detection(c["label"], (int(x / s), int(y / s), int(w / s), int(h / s)),
                              ((x + w / 2) / s, (y + h / 2) / s), c["area_small"] / (s * s), c["circ"]))
    dets.sort(key=lambda d: (d.bbox[1] // 50, d.bbox[0]))      # đánh số từ trên xuống, trái sang
    return Result(dets, count_labels(dets), (time.perf_counter() - t0) * 1000, method, clf.name, mask)


def count_labels(dets):
    counts = {k: 0 for k in DISPLAY_CLASSES}
    for d in dets:
        counts[d.label] = counts.get(d.label, 0) + 1
    return counts


def run(image_bgr, engine="yolo", method="watershed", classifier="luat", conf=YOLO_CONF):
    """Điểm vào chung cho cả phần mềm:
       engine = "yolo"   -> mô hình học sâu YOLO (models/fruit_model.pt), 6 loại quả
       engine = "opencv" -> xử lý ảnh truyền thống (tách màu HSV + watershed/Hough + luật/SVM)"""
    if engine not in ENGINES:
        raise ValueError(f"engine phải thuộc {ENGINES}")
    if engine == "yolo":
        from .yolo_detector import get_yolo
        return get_yolo().detect(image_bgr, conf=conf)
    return detect(image_bgr, method, classifier)


_FONT_CACHE = {}
_FONT_FILES = ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/tahoma.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf",
               "/System/Library/Fonts/Supplemental/Arial.ttf"]


def _font(size):
    """Font TrueType có dấu tiếng Việt (cv2.putText không vẽ được chữ có dấu)."""
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    font = None
    try:
        from PIL import ImageFont
        for f in _FONT_FILES:
            if Path(f).exists():
                font = ImageFont.truetype(f, size)
                break
    except ImportError:
        pass
    _FONT_CACHE[size] = font
    return font


def label_text(d, i=None):
    name = CLASS_INFO.get(d.label, {"vi": d.label})["vi"]
    txt = f"{i}. {name}" if i is not None else name
    if d.score < 0.999:
        txt += f" {d.score:.2f}"
    return txt


def draw(image_bgr, result, show_summary=True):
    """F06: vẽ khung + số thứ tự + tên loại quả (tiếng Việt) và dòng tổng kết."""
    out = image_bgr.copy()
    H, W = out.shape[:2]
    th = max(2, int(round(max(H, W) / 400)))
    fsize = max(14, int(max(H, W) / 45))
    for d in result.detections:
        x, y, w, h = d.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), CLASS_INFO.get(d.label, {"color": (255, 255, 255)})["color"], th)
    font = _font(fsize)
    texts = [(label_text(d, i), d) for i, d in enumerate(result.detections, 1)]
    summary = None
    if show_summary:
        parts = [f"{CLASS_INFO[k]['vi']}: {v}" for k, v in result.counts.items() if v]
        summary = "  ".join(parts) + f"   |   Tổng: {result.total}"
    if font is not None:
        from PIL import Image, ImageDraw
        im = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(im)
        for txt, d in texts:
            x, y, w, h = d.bbox
            b, g, r = CLASS_INFO.get(d.label, {"color": (255, 255, 255)})["color"]
            l, t, rr, bb = dr.textbbox((0, 0), txt, font=font)
            tw, tht = rr - l, bb - t
            ty = y - tht - 8 if y - tht - 8 >= 0 else y + 2
            dr.rectangle([x, ty, x + tw + 8, ty + tht + 8], fill=(r, g, b))
            dr.text((x + 4, ty + 4 - t), txt, font=font, fill=(0, 0, 0))
        if summary:                                   # dòng tổng kết ở góc dưới, không che nhãn
            l, t, rr, bb = dr.textbbox((0, 0), summary, font=font)
            y0 = H - (bb - t) - 14
            dr.rectangle([0, y0, rr - l + 16, H], fill=(0, 0, 0))
            dr.text((8, y0 + 7 - t), summary, font=font, fill=(255, 255, 255))
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    # dự phòng khi không có font: chữ không dấu
    fs = fsize / 30
    for txt, d in texts:
        x, y, w, h = d.bbox
        txt = _no_accent(txt)
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        ty = max(tht + 4, y - 4)
        cv2.rectangle(out, (x, ty - tht - 4), (x + tw + 4, ty + 2), CLASS_INFO[d.label]["color"], -1)
        cv2.putText(out, txt, (x + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(1, th - 1))
    if summary:
        txt = _no_accent(summary)
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(out, (0, 0), (tw + 16, tht + 18), (0, 0, 0), -1)
        cv2.putText(out, txt, (8, tht + 8), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)
    return out


def _no_accent(s):
    import unicodedata
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
