"""Kiểm tra tên lớp có thống nhất giữa config, YOLO, bộ luật, SVM và nhãn dữ liệu.
Cách chạy:  python kiem_tra_nhan.py [thư_mục_dữ_liệu]   (mặc định dataset/de6/test)"""
import sys, glob, collections
sys.path.insert(0, '.')
from src.config import CLASSES, TRAD_CLASSES, DISPLAY_CLASSES, ALL_LABELS, NEG_LABEL, YOLO_NAMES, CLASS_INFO
from src.yolo_detector import _name_to_key
from src.detection import RuleClassifier, get_classifier
from src.evaluation import load_labels
import numpy as np
ok = True
def chk(cond, msg):
    global ok
    print(("OK   " if cond else "LỖI ") + msg); ok &= bool(cond)
print("CLASSES        :", CLASSES)
chk(CLASSES == ["tao", "chuoi", "nho", "cam", "dua", "dua_hau"], "config.CLASSES đúng 6 lớp, đúng thứ tự Apple..Watermelon")
chk(TRAD_CLASSES == CLASSES and DISPLAY_CLASSES == CLASSES, "OpenCV và giao diện dùng cùng 6 lớp")
chk(ALL_LABELS == [NEG_LABEL] + CLASSES, "SVM: 7 nhãn = 'không phải quả' + 6 lớp")
m = [_name_to_key(n) for n in YOLO_NAMES]
print("YOLO_NAMES ->  :", dict(zip(YOLO_NAMES, m)))
chk(m == CLASSES, "Tên lớp YOLO (Apple..Watermelon) ánh xạ đúng thứ tự sang 6 lớp")
# nhãn dữ liệu
L = load_labels(sys.argv[1] if len(sys.argv) > 1 else "dataset/de6/test")
seen = collections.Counter(l for v in L.values() for l, _ in v["objects"]) if "objects" in next(iter(L.values())) else None
if seen is None:
    seen = collections.Counter(k for v in L.values() for k, n in v["counts"].items() for _ in range(n))
print("Nhãn tập de6   :", dict(seen))
chk(set(seen) <= set(CLASSES), "Nhãn đọc từ data.yaml của tập dễ đều thuộc 6 lớp")
# luật: thử mọi vectơ đặc trưng ngẫu nhiên -> nhãn trả về phải thuộc 6 lớp
from src.detection import N_FEAT
rc = RuleClassifier(); rng = np.random.default_rng(0)
X = rng.random((3000, N_FEAT)).astype(np.float32)
X[:, :18] /= X[:, :18].sum(1, keepdims=True)
out = set(rc.predict(X))
print("Luật trả về    :", out)
chk(out <= set(CLASSES), "Bộ luật chỉ trả về nhãn trong 6 lớp")
svm = get_classifier("svm")
if svm.name == "svm":
    out = set(svm.predict(X)); print("SVM trả về     :", out)
    chk(out <= set(ALL_LABELS), "SVM chỉ trả về 'không phải quả' hoặc 6 lớp")
extra = [k for k in CLASS_INFO if k not in CLASSES]
chk(not extra, f"CLASS_INFO không có lớp thừa ({extra})")
print("\nKẾT LUẬN:", "THỐNG NHẤT" if ok else "CÓ CHỖ CẦN SỬA")
