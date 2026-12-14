"""
TIỀN XỬ LÝ ẢNH
  - Đọc / ghi ảnh (hỗ trợ đường dẫn tiếng Việt trên Windows)
  - Chuẩn hóa: resize, cân bằng sáng CLAHE, làm mịn
  - Phân đoạn màu HSV -> mặt nạ "có thể là quả"
  - Làm sạch mặt nạ: ngưỡng S thích nghi (Otsu), opening, closing, bỏ vùng nhỏ, lấp lỗ
"""
import cv2
import numpy as np

from .config import ACTIVE_COLORS, COLOR_RANGES, PARAMS


# ----------------------------------------------------------------------------- đọc / ghi
def imread_unicode(path):
    """cv2.imread không đọc được đường dẫn có dấu tiếng Việt trên Windows -> dùng imdecode."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Không đọc được ảnh: {path}")
    return to_bgr(img)


def imwrite_unicode(path, img):
    ext = "." + str(path).rsplit(".", 1)[-1]
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(path))
    return ok


def to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:                       # PNG có kênh trong suốt
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


# ----------------------------------------------------------------------------- chuẩn hóa
def resize_max(img, max_side):
    h, w = img.shape[:2]
    s = min(1.0, max_side / float(max(h, w)))
    if s < 1.0:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return img, s


def normalize_lighting(img):
    """CLAHE trên kênh độ sáng L của không gian LAB: làm sáng vùng bóng, giữ nguyên màu."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def preprocess(img, p=None):
    """Trả về (ảnh đã chuẩn hóa, hệ số scale so với ảnh gốc)."""
    p = p or PARAMS
    img, s = resize_max(to_bgr(img), p["max_side"])
    if p["use_clahe"]:
        img = normalize_lighting(img)
    k = p["blur_ksize"]
    if k and k > 1:
        img = cv2.GaussianBlur(img, (k | 1, k | 1), 0)
    return img, s


# ----------------------------------------------------------------------------- phân đoạn màu
def color_mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return mask


def adaptive_saturation(mask, hsv, p):
    """Nền cùng tông màu với quả (bàn gỗ, giỏ mây...) cũng lọt qua ngưỡng H.
    Quả thường có độ bão hòa S cao hơn nền -> ngưỡng Otsu trên kênh S của các điểm thuộc mặt nạ.
    Chỉ áp dụng khi phân bố S có 2 cụm tách biệt rõ (để không cắt nhầm khi mặt nạ toàn quả)."""
    s_vals = hsv[:, :, 1][mask > 0]
    if s_vals.size < 100:
        return mask
    t, _ = cv2.threshold(s_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi = s_vals[s_vals <= t], s_vals[s_vals > t]
    if lo.size < 0.1 * s_vals.size or hi.size == 0 or hi.mean() - lo.mean() < p["s_gap"]:
        return mask
    return cv2.bitwise_and(mask, (hsv[:, :, 1] > t).astype(np.uint8) * 255)


def suppress_background(mask, hsv, p):
    """Khi nền (bàn gỗ, khăn cam...) có màu nằm trong dải màu quả, phần lớn VIỀN ẢNH sẽ lọt vào mặt nạ.
    Ước lượng màu nền từ dải viền ảnh rộng 5%, rồi chỉ giữ điểm ảnh khác nền rõ rệt:
    độ bão hòa S cao hơn 95% điểm nền (+10) hoặc sắc màu H lệch khỏi màu nền > 8.
    Chỉ áp dụng khi viền ảnh lọt mặt nạ nhiều và có độ bão hòa trung vị thấp (nền gỗ, giấy...)."""
    h, w = mask.shape
    m = max(2, int(0.05 * min(h, w)))
    border = np.zeros_like(mask, bool)
    border[:m, :] = border[-m:, :] = True
    border[:, :m] = border[:, -m:] = True
    inb = (mask > 0) & border
    if inb.sum() < p["bg_border_frac"] * border.sum():
        return mask
    bg = hsv[inb]
    if np.median(bg[:, 1]) > p["bg_max_s"]:
        return mask        # viền là quả thật (ảnh chụp cận đống cam) chứ không phải nền nhạt màu
    s_thr = np.percentile(bg[:, 1], 95) + 10
    h_bg = float(np.median(bg[:, 0]))
    dh = np.abs(hsv[:, :, 0].astype(np.int16) - h_bg)
    dh = np.minimum(dh, 180 - dh)                      # H là góc trên vòng tròn màu
    keep = (hsv[:, :, 1] > s_thr) | (dh > 8)
    return cv2.bitwise_and(mask, keep.astype(np.uint8) * 255)


def fill_holes(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 255, thickness=cv2.FILLED)
    return out


def remove_small(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels].astype(np.uint8) * 255


def kernel_size(base, frac, mask):
    """Kích thước kernel tỉ lệ với ảnh: max(base, frac * cạnh ngắn), luôn là số lẻ."""
    k = max(int(base), int(frac * min(mask.shape[:2])))
    return int(k | 1)


def clean_mask(mask, p, min_area=0):
    ok = kernel_size(p["open_ksize"], p["open_frac"], mask)
    ck = kernel_size(p["close_ksize"], p["close_frac"], mask)
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok))
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ko)      # xóa đốm nhiễu
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc)     # lấp lỗ do phản sáng
    if min_area:
        mask = remove_small(mask, min_area)
    return fill_holes(mask)


def fruit_mask(img_small, p=None, colors=None):
    """Mặt nạ nhị phân các vùng có màu của trái cây (hợp các dải màu đang bật)."""
    p = p or PARAMS
    hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for c in (colors or ACTIVE_COLORS):
        mask |= color_mask(hsv, COLOR_RANGES[c])
    if p["adaptive_s"]:
        mask = suppress_background(mask, hsv, p)
        mask = adaptive_saturation(mask, hsv, p)
    min_area = p["min_area_frac"] * mask.shape[0] * mask.shape[1]
    return clean_mask(mask, p, min_area * 0.5), hsv


# ----------------------------------------------------------------------------- nền trơn: tách tiền cảnh
def _border_pixels(arr, frac=0.05):
    h, w = arr.shape[:2]
    m = max(2, int(frac * min(h, w)))
    return np.concatenate([arr[:m].reshape(-1, arr.shape[2]), arr[-m:].reshape(-1, arr.shape[2]),
                           arr[:, :m].reshape(-1, arr.shape[2]), arr[:, -m:].reshape(-1, arr.shape[2])])


LAB_W = np.array([0.4, 1.0, 1.0], np.float32)     # giảm trọng số độ sáng L: bóng đổ, vệt sáng không bị coi là quả


def background_model(img_small):
    """Ước lượng màu nền từ viền ảnh (không gian LAB). Trả về (màu_nền, độ_lệch_viền).
    độ_lệch_viền nhỏ (< plain_bg_max) nghĩa là ảnh có nền trơn (bàn trắng, giấy, khăn một màu)."""
    lab = cv2.cvtColor(img_small, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = _border_pixels(lab)
    med = np.median(b, 0)
    spread = float(np.percentile(np.sqrt((((b - med) * LAB_W) ** 2).sum(1)), 75))
    return med, spread, lab


def foreground_mask(img_small, p=None):
    """Tách quả khỏi NỀN TRƠN: điểm ảnh có màu khác màu nền đủ xa (khoảng cách LAB, giảm trọng số độ sáng),
    ngưỡng chọn tự động bằng Otsu và không nhỏ hơn fg_min_dist. Trả về (mặt nạ, hsv) hoặc (None, hsv)
    nếu nền không trơn (khi đó dùng cách phân đoạn theo dải màu)."""
    p = p or PARAMS
    hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)
    med, spread, lab = background_model(img_small)
    if spread > p["plain_bg_max"]:
        return None, hsv
    d = np.sqrt((((lab - med) * LAB_W) ** 2).sum(2))
    d8 = np.clip(d * 2, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(t / 2.0, p["fg_min_dist"], 2.5 * spread)
    mask = ((d > t) * 255).astype(np.uint8)
    min_area = p["min_area_frac"] * mask.shape[0] * mask.shape[1]
    return clean_mask(mask, p, min_area * 0.5), hsv


# ----------------------------------------------------------------------------- nền trắng/xám nhăn, có bóng
def white_bg_mask(img_small, p=None):
    """Tách quả khỏi NỀN TRẮNG / XÁM KHÔNG MÀU (vải, giấy) kể cả khi nền nhăn, có bóng đổ, sáng không đều.
    Nền trắng hay bóng của nó đều có độ bão hòa S thấp, còn táo, chuối, cam có màu đậm (S cao), nên chỉ cần
    ngưỡng Otsu trên kênh S của toàn ảnh. Chỉ dùng khi viền ảnh có S trung vị thấp (nền không màu) và phân
    bố S có 2 cụm rõ. Trả về (mặt nạ, hsv) hoặc (None, hsv)."""
    p = p or PARAMS
    hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1]
    border_s = _border_pixels(hsv)[:, 1]
    if np.median(border_s) > p["white_bg_max_s"]:
        return None, hsv
    t, _ = cv2.threshold(S, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(float(t), p["white_bg_min_t"])
    hi = S[S > t]
    if hi.size < 0.005 * S.size or hi.mean() - S[S <= t].mean() < p["s_gap"]:
        return None, hsv                                  # không có 2 cụm S rõ ràng
    mask = ((S > t) * 255).astype(np.uint8)
    min_area = p["min_area_frac"] * mask.shape[0] * mask.shape[1]
    return clean_mask(mask, p, min_area * 0.5), hsv


def object_mask(img_small, p=None):
    """Chọn cách tách tiền cảnh theo loại nền (dùng chung cho nhận diện và lấy mẫu huấn luyện):
      1. Nền trơn tuyệt đối (viền ảnh gần như đồng màu, độ lệch LAB <= plain_strict_max, vd. ảnh nền trắng tinh
         của tập dễ): khoảng cách màu LAB so với nền (foreground_mask).
      2. Nền trắng/xám không màu nhưng nhăn, có bóng, sáng không đều (ảnh tự chụp trên vải): ngưỡng Otsu kênh S.
      3. Nền trơn có độ lệch vừa: foreground_mask.
    Trả về (mặt nạ, hsv) hoặc (None, hsv) nếu không thuộc trường hợp nào (dùng phân đoạn theo dải màu)."""
    p = p or PARAMS
    if p.get("use_plain_bg") and background_model(img_small)[1] <= p["plain_strict_max"]:
        mask, hsv = foreground_mask(img_small, p)
        if mask is not None:
            return mask, hsv
    if p.get("use_white_bg"):
        mask, hsv = white_bg_mask(img_small, p)
        if mask is not None:
            return mask, hsv
    if p.get("use_plain_bg"):
        return foreground_mask(img_small, p)
    return None, cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)
