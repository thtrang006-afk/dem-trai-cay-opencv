"""
Cấu hình chung của dự án: loại quả, ngưỡng màu HSV, tham số xử lý, đường dẫn.
HSV trong OpenCV: H thuộc [0, 179], S và V thuộc [0, 255].
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "images" / "input"
OUTPUT_DIR = ROOT / "images" / "output"
DATASET_DIR = ROOT / "dataset"
MODEL_PATH = ROOT / "models" / "fruit_model.yml"
RESULTS_DIR = ROOT / "results"

YOLO_MODEL_PATH = ROOT / "models" / "fruit_model.pt"   # mô hình YOLO huấn luyện ở Bước 1
YOLO_ONNX_PATH = ROOT / "models" / "fruit_model.onnx"  # cùng mô hình, xuất sang ONNX để chạy bằng cv2.dnn (OpenCV)
YOLO_NAMES = ["Apple", "Banana", "Grape", "Orange", "Pineapple", "Watermelon"]   # thứ tự lớp khi huấn luyện

# ------------------------------------------------------------------ các loại quả
# 6 loại quả của mô hình YOLO (cùng thứ tự với data.yaml của dataset Fruit Detection)
CLASSES = ["tao", "chuoi", "nho", "cam", "dua", "dua_hau"]
# Phương pháp OpenCV truyền thống dùng CÙNG 6 loại để so sánh công bằng với YOLO
TRAD_CLASSES = list(CLASSES)
# Mọi nhãn có thể xuất hiện trong kết quả (để thống kê / đánh giá)
DISPLAY_CLASSES = list(CLASSES)

CLASS_INFO = {
    "tao":     {"vi": "Táo",     "color": (40, 40, 220),   "aliases": ["apple", "apples", "tao", "red_apple", "green_apple"]},
    "chuoi":   {"vi": "Chuối",   "color": (0, 230, 255),   "aliases": ["banana", "bananas", "chuoi"]},
    "nho":     {"vi": "Nho",     "color": (160, 40, 140),  "aliases": ["grape", "grapes", "nho"]},
    "cam":     {"vi": "Cam",     "color": (0, 140, 255),   "aliases": ["orange", "oranges", "cam", "quyt", "mandarin"]},
    "dua":     {"vi": "Dứa",     "color": (0, 180, 120),   "aliases": ["pineapple", "pineapples", "dua", "thom"]},
    "dua_hau": {"vi": "Dưa hấu", "color": (80, 200, 40),   "aliases": ["watermelon", "watermelons", "dua_hau"]},
}

# Bộ phân loại SVM của phương pháp truyền thống: id 0 = "không phải quả"
NEG_LABEL = "khong_phai_qua"
ALL_LABELS = [NEG_LABEL] + TRAD_CLASSES      # vị trí trong list = id lớp của SVM

# ------------------------------------------------------------------ ngưỡng màu
# Mặt nạ "có thể là quả" = hợp của các dải màu dưới đây.
COLOR_RANGES = {
    "do":   [((0, 90, 35), (6, 255, 255)), ((165, 90, 35), (179, 255, 255))],
    "cam":  [((7, 110, 60), (21, 255, 255))],
    "vang": [((22, 90, 60), (31, 255, 255))],
    "xanh": [((32, 80, 60), (80, 255, 255))],     # táo xanh, nho xanh, vỏ dưa hấu (dễ lẫn lá cây)
    "tim":  [((120, 40, 25), (164, 255, 255))],   # nho tím / nho đỏ sẫm
}
ACTIVE_COLORS = ["do", "cam", "vang", "xanh", "tim"]

# ------------------------------------------------------------------ tham số xử lý
PARAMS = {
    "plain_strict_max": 5.0, # viền ảnh lệch màu <= 5 (nền trắng tinh, tập dễ) -> tách theo khoảng cách màu LAB
    "use_white_bg": True,    # nền trắng/xám không màu (vải nhăn, có bóng): tách quả bằng ngưỡng Otsu trên kênh S
    "white_bg_max_s": 80,    # viền ảnh có S trung vị < 80 -> coi là nền không màu
    "white_bg_min_t": 40.0,  # ngưỡng S tối thiểu
    "use_plain_bg": True,    # ảnh nền trơn: tách quả theo độ khác màu so với nền (ổn định hơn dải màu)
    "plain_bg_max": 15.0,    # độ lệch màu của viền ảnh nhỏ hơn ngưỡng này -> coi là nền trơn
    "fg_min_dist": 18.0,     # khoảng cách màu tối thiểu so với nền để là tiền cảnh
    "rel_max_min_plain": 0.08,  # nền trơn: chỉ bỏ vùng nhỏ hơn 8% vùng lớn nhất (quả chuối mảnh vẫn được giữ)
    "max_side": 800,         # resize cạnh dài nhất về <= 800 px
    "use_clahe": True,       # cân bằng sáng kênh L (LAB)
    "blur_ksize": 5,         # Gaussian blur
    "open_ksize": 5,         # morphology opening (tối thiểu 5 px hoặc 1% cạnh ngắn của ảnh)
    "open_frac": 0.01,
    "close_ksize": 9,        # morphology closing (tối thiểu 9 px hoặc 3% cạnh ngắn của ảnh)
    "close_frac": 0.03,
    "min_area_frac": 0.006, # vùng < 0.06% diện tích ảnh bị loại
    "rel_max_min": 0.25,     # vùng < 25% diện tích vùng lớn nhất trong ảnh bị loại
    "rel_area_min": 0.2,     # vùng < 20% diện tích trung vị bị loại (mảnh vụn)
    "min_circularity": 0.3,  # quả tròn: độ tròn tối thiểu
    "adaptive_s": True,      # ngưỡng S thích nghi (Otsu) khi nền lẫn màu
    "s_gap": 60,
    "bg_border_frac": 0.15,  # > 15% viền ảnh lọt mặt nạ ...
    "bg_max_s": 150,         # ... và S trung vị của phần viền đó < 150 -> coi là nền cùng màu quả -> khử nền
    "dominant_frac": 0.7,    # vùng có >= 70% điểm ảnh cùng 1 dải màu -> không tách theo màu
    "single_aspect": 0.6,    # vùng có tỉ lệ cạnh >= 0.6 và độ đặc >= 0.92 coi là 1 quả, không tách
    "single_solidity": 0.92,
    "single_max_frac": 0.9,  # ... và không phủ gần kín ảnh
    "peak_ratio": 0.5,       # watershed: đỉnh phải cao hơn 50% bán kính lớn nhất của vùng
    "peak_window": 0.7,      # watershed: cửa sổ cực đại cục bộ (x bán kính)
}

ENGINES = ("yolo", "opencv")                       # bộ nhận diện: học sâu YOLO / xử lý ảnh truyền thống
METHODS = ("contour", "watershed", "hough")       # cách tách các quả dính nhau
CLASSIFIERS = ("svm", "luat")                      # svm = mô hình học; luat = luật màu + hình dạng
YOLO_CONF = 0.25                                   # ngưỡng tin cậy tối thiểu của YOLO
YOLO_IOU = 0.5                                     # ngưỡng IoU khi loại khung trùng (NMS)
