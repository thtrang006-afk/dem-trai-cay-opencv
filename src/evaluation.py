"""
ĐÁNH GIÁ, HUẤN LUYỆN, GÁN NHÃN  (CN10)

Nhãn của mỗi tập dataset/<train|val|test>/ có thể ở 1 trong 3 dạng:
  labels.json : {"chup/a.jpg": [{"label": "cam", "box": [x, y, w, h]}, ...]}   (đầy đủ nhất)
  *.xml       : Pascal VOC cạnh ảnh (bộ Kaggle "Fruit Images for Object Detection")
  labels.csv  : file,tao,chuoi,nho,cam,dua,dua_hau    (chỉ số lượng -> chỉ đánh giá phần ĐẾM)
Thư mục con đầu tiên của ảnh (chup/, tai_ve/) được dùng làm "nhóm ảnh" khi thống kê.

Độ đo:
  Đếm (tổng)           : MAE, RMSE, MAPE, Accuracy (đúng tuyệt đối), Accuracy ±1, Bias
  Đếm theo loại        : MAE từng loại quả
  Phát hiện            : Precision, Recall, F1, mIoU (IoU >= 0.5, không xét loại)
  Phát hiện + phân loại: Precision, Recall, F1 từng loại và trung bình (macro F1)
  Phân loại            : Accuracy trên các quả phát hiện đúng vị trí, ma trận nhầm lẫn
  Tốc độ               : ms / ảnh
"""
import csv
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .config import (ALL_LABELS, CLASS_INFO, CLASSES, DISPLAY_CLASSES, METHODS, MODEL_PATH, NEG_LABEL, PARAMS,
                     RESULTS_DIR)
from .detection import (RuleClassifier, SVMClassifier, detect, region_features, reload_model, run,
                        split_contour, split_hough, split_watershed)
from .preprocessing import foreground_mask, fruit_mask, imread_unicode, preprocess, object_mask

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ============================================================================ nhãn
def _alias_map():
    m = {}
    for k, info in CLASS_INFO.items():
        for a in info["aliases"] + [k]:
            m[a.lower()] = k
    return m


def load_labels(split_dir):
    """Trả về {đường_dẫn_tương_đối: {"objects": [(label, (x,y,w,h)), ...] | None, "counts": {loại: n}}}"""
    root = Path(split_dir)
    out = {}
    # labels.json ở thư mục này và ở các thư mục con trực tiếp (vd. dataset/train/chup/labels.json)
    for js in [root / "labels.json", *sorted(root.glob("*/labels.json"))]:
        if not js.exists():
            continue
        prefix = "" if js.parent == root else js.parent.name + "/"
        for rel, objs in json.loads(js.read_text(encoding="utf-8")).items():
            objs = [(o["label"], tuple(int(v) for v in o["box"])) for o in objs if o["label"] in DISPLAY_CLASSES]
            out[prefix + rel.replace("\\", "/")] = {"objects": objs, "counts": Counter(l for l, _ in objs)}
    amap = _alias_map()
    for xml in root.rglob("*.xml"):
        img = next((xml.with_suffix(e) for e in IMG_EXT if xml.with_suffix(e).exists()), None)
        if img is None:
            continue
        rel = img.relative_to(root).as_posix()
        if rel in out:
            continue
        objs = []
        for ob in ET.parse(xml).getroot().iter("object"):
            lab = amap.get(ob.findtext("name", "").strip().lower())
            if lab is None:
                continue
            bb = ob.find("bndbox")
            x1, y1, x2, y2 = (int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
            objs.append((lab, (x1, y1, x2 - x1, y2 - y1)))
        out[rel] = {"objects": objs, "counts": Counter(l for l, _ in objs)}
    _load_yolo_txt(root, out, amap)
    cs = root / "labels.csv"
    if cs.exists():
        with open(cs, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                rel = row["file"].strip().replace("\\", "/")
                if rel not in out:
                    out[rel] = {"objects": None,
                                "counts": Counter({k: int(row.get(k) or 0) for k in DISPLAY_CLASSES})}
    return out


def _yolo_names(root):
    """Tên lớp theo thứ tự id: đọc data.yaml / classes.txt ở thư mục này hoặc thư mục cha."""
    for d in [root, root.parent, root.parent.parent]:
        y = d / "data.yaml"
        if y.exists():
            names, inside = None, False
            text = y.read_text(encoding="utf-8")
            try:
                import yaml
                names = yaml.safe_load(text).get("names")
            except Exception:
                # đọc tay dạng  names: ['Apple', 'Banana', ...]
                for line in text.splitlines():
                    if line.strip().startswith("names:") and "[" in line:
                        names = [n.strip(" '\"") for n in line.split("[", 1)[1].rsplit("]", 1)[0].split(",")]
            if isinstance(names, dict):
                names = [names[k] for k in sorted(names)]
            if names:
                return list(names)
        t = d / "classes.txt"
        if t.exists():
            return [l.strip() for l in t.read_text(encoding="utf-8").splitlines() if l.strip()]
    return ["Apple", "Banana", "Grape", "Orange", "Pineapple", "Watermelon"]


def _load_yolo_txt(root, out, amap):
    """Nhãn định dạng YOLO: <thư mục>/images/a.jpg + <thư mục>/labels/a.txt,
    mỗi dòng 'id cx cy w h' (tọa độ chuẩn hóa 0-1). Có thể có nhiều thư mục con (chup/, tai_ve/)."""
    for lbl_dir in [p for p in [root / "labels", *root.glob("*/labels")] if p.is_dir()]:
        img_dir = lbl_dir.parent / "images"
        if not img_dir.is_dir():
            continue
        names = _yolo_names(lbl_dir.parent)
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
            rel = img.relative_to(root).as_posix()
            if rel in out:
                continue
            txt = lbl_dir / (img.stem + ".txt")
            objs = []
            if txt.exists():
                W, H = _image_size(img)
                for line in txt.read_text(encoding="utf-8").splitlines():
                    p = line.split()
                    if len(p) < 5:
                        continue
                    cid = int(float(p[0]))
                    name = names[cid] if cid < len(names) else str(cid)
                    lab = amap.get(str(name).lower(), str(name).lower())
                    cx, cy, bw, bh = (float(v) for v in p[1:5])
                    objs.append((lab, (int((cx - bw / 2) * W), int((cy - bh / 2) * H), int(bw * W), int(bh * H))))
            out[rel] = {"objects": objs, "counts": Counter(l for l, _ in objs)}


def _image_size(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        img = imread_unicode(path)
        return img.shape[1], img.shape[0]


def group_of(rel):
    """Nhóm ảnh để thống kê riêng: thư mục con đầu tiên (chup / tai_ve). Ảnh nằm thẳng trong
    images/ của bộ dữ liệu tải về được xếp vào nhóm 'tai_ve'."""
    parts = rel.split("/")
    if len(parts) > 1 and parts[0] not in ("images", "labels"):
        return parts[0]
    return "tai_ve" if parts[0] == "images" else "khac"


# ============================================================================ so khớp
def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match(pred_boxes, gt_boxes, thr=0.5):
    """Ghép tham lam theo IoU giảm dần. Trả về danh sách (i_pred, j_gt, iou)."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred_boxes) for j, g in enumerate(gt_boxes)),
                   reverse=True)
    up, ug, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in up or j in ug:
            continue
        up.add(i)
        ug.add(j)
        out.append((i, j, v))
    return out


# ============================================================================ đánh giá
def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def average_precision(rows, cls, thr):
    """AP của 1 loại quả tại ngưỡng IoU thr (nội suy 101 điểm, tích phân hình thang như Ultralytics;
    phát hiện hoàn hảo cho AP = 99,5%).
    Các khung dự đoán của mọi ảnh được xếp theo độ tin cậy giảm dần; mỗi khung là TP nếu khớp
    (IoU >= thr) một khung thật cùng loại chưa được khớp, ngược lại là FP."""
    preds, gts, npos = [], {}, 0
    for i, r in enumerate(rows):
        g = [b for l, b in (r["gts"] or []) if l == cls]
        gts[i] = (g, [False] * len(g))
        npos += len(g)
        preds += [(sc, i, b) for l, b, sc in r["preds"] if l == cls]
    if npos == 0:
        return None
    preds.sort(key=lambda t: -t[0])
    tp = np.zeros(len(preds))
    for k, (_, i, b) in enumerate(preds):
        g, used = gts[i]
        best, bj = 0.0, -1
        for j, gb in enumerate(g):
            v = iou(b, gb)
            if v > best:
                best, bj = v, j
        if best >= thr and not used[bj]:
            used[bj] = True
            tp[k] = 1
    if not len(preds):
        return 0.0
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / npos
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    if len({t[0] for t in preds}) == 1:
        # Mọi khung cùng một điểm tin cậy (OpenCV truyền thống luôn = 1): không có thứ tự xếp hạng nên đường
        # Precision-Recall chỉ có MỘT điểm (P, R) cuối cùng -> không được dựa vào thứ tự ngẫu nhiên của các khung.
        rec, prec = rec[-1:], prec[-1:]
    mpre = np.concatenate([[1.0], prec, [0.0]])
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))      # đường bao precision
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))       # tích phân hình thang (giống Ultralytics)


def summarize(rows):
    if not rows:
        return {}
    gt = np.array([r["gt_total"] for r in rows], float)
    pr = np.array([r["pred_total"] for r in rows], float)
    err = pr - gt
    nz = gt > 0
    s = {"so_anh": len(rows),
         "MAE": float(np.mean(np.abs(err))),
         "RMSE": float(math.sqrt(np.mean(err ** 2))),
         "MAPE_%": float(np.mean(np.abs(err[nz]) / gt[nz]) * 100) if nz.any() else float("nan"),
         # Count Accuracy = (1 - |N_dự_đoán - N_thực| / N_thực) x 100%, chặn dưới ở 0%
         "CountAcc_%": float(np.mean(np.clip(1 - np.abs(err[nz]) / gt[nz], 0, 1)) * 100) if nz.any() else float("nan"),
         "Accuracy_%": float(np.mean(err == 0) * 100),
         # ảnh "đúng hoàn toàn": số quả của TỪNG loại đều khớp nhãn (đếm đúng + nhận đúng loại)
         "Dung_hoan_toan_%": float(np.mean([all(r["pred"].get(k, 0) == r["gt"].get(k, 0) for k in DISPLAY_CLASSES)
                                             for r in rows]) * 100),
         "Acc_pm1_%": float(np.mean(np.abs(err) <= 1) * 100),
         "Bias": float(np.mean(err)),
         "ms_per_anh": float(np.mean([r["ms"] for r in rows]))}
    for k in DISPLAY_CLASSES:
        s[f"MAE_{k}"] = float(np.mean([abs(r["pred"].get(k, 0) - r["gt"].get(k, 0)) for r in rows]))
    det = [r for r in rows if r["det"] is not None]
    if det:
        tp = sum(r["det"]["tp"] for r in det)
        fp = sum(r["det"]["fp"] for r in det)
        fn = sum(r["det"]["fn"] for r in det)
        p, rc, f1 = _prf(tp, fp, fn)
        ious = [v for r in det for v in r["det"]["ious"]]
        s.update({"Precision_%": p * 100, "Recall_%": rc * 100, "F1_%": f1 * 100,
                  "mIoU": float(np.mean(ious)) if ious else 0.0})
        f1s, ap50s, aps = [], [], []
        TPc = FPc = FNc = 0
        for k in DISPLAY_CLASSES:
            tpk = sum(r["det"]["cls"][k][0] for r in det)
            fpk = sum(r["det"]["cls"][k][1] for r in det)
            fnk = sum(r["det"]["cls"][k][2] for r in det)
            TPc, FPc, FNc = TPc + tpk, FPc + fpk, FNc + fnk
            pk, rk, fk = _prf(tpk, fpk, fnk)
            s[f"P_{k}_%"], s[f"R_{k}_%"], s[f"F1_{k}_%"] = pk * 100, rk * 100, fk * 100
            if tpk + fpk + fnk:
                f1s.append(fk)
            ap50 = average_precision(det, k, 0.5)
            if ap50 is not None:                       # chỉ tính loại có trong nhãn thật
                ap_all = [average_precision(det, k, t) for t in np.arange(0.5, 0.96, 0.05)]
                s[f"AP50_{k}_%"] = ap50 * 100
                s[f"AP50_95_{k}_%"] = float(np.mean(ap_all)) * 100
                ap50s.append(ap50)
                aps.append(np.mean(ap_all))
        # Phát hiện ĐÚNG VỊ TRÍ VÀ ĐÚNG LOẠI (khung chỉ tính TP khi IoU >= ngưỡng VÀ cùng loại quả)
        pc, rc2, fc = _prf(TPc, FPc, FNc)
        s.update({"P_loai_%": pc * 100, "R_loai_%": rc2 * 100, "F1_loai_%": fc * 100})
        s["macroF1_%"] = float(np.mean(f1s) * 100) if f1s else 0.0
        s["mAP50_%"] = float(np.mean(ap50s) * 100) if ap50s else 0.0
        s["mAP50_95_%"] = float(np.mean(aps) * 100) if aps else 0.0
        conf = np.zeros((len(DISPLAY_CLASSES), len(DISPLAY_CLASSES)), int)
        for r in det:
            conf += r["det"]["conf"]
        s["Acc_phan_loai_%"] = float(np.trace(conf) / conf.sum() * 100) if conf.sum() else 0.0
        s["_confusion"] = conf.tolist()
    return s


def evaluate_image(img, info, engine, method, classifier, iou_thr=0.5):
    res = run(img, "yolo") if engine == "yolo" else detect(img, method, classifier)
    C = DISPLAY_CLASSES
    pred = Counter(d.label for d in res.detections)
    row = {"pred_total": res.total, "gt_total": sum(info["counts"].values()),
           "pred": {k: pred.get(k, 0) for k in C}, "gt": {k: info["counts"].get(k, 0) for k in C},
           "ms": res.time_ms, "det": None, "result": res,
           "preds": [(d.label, d.bbox, d.score) for d in res.detections], "gts": info["objects"]}
    if info["objects"] is not None:
        gt_boxes = [b for _, b in info["objects"]]
        gt_labs = [l for l, _ in info["objects"]]
        pb = [d.bbox for d in res.detections]
        pl = [d.label for d in res.detections]
        m = match(pb, gt_boxes, iou_thr)
        conf = np.zeros((len(C), len(C)), int)
        for i, j, _ in m:
            if gt_labs[j] in C and pl[i] in C:
                conf[C.index(gt_labs[j]), C.index(pl[i])] += 1
        cls = {}
        for k in C:
            pi = [i for i, l in enumerate(pl) if l == k]
            gj = [j for j, l in enumerate(gt_labs) if l == k]
            mk = match([pb[i] for i in pi], [gt_boxes[j] for j in gj], iou_thr)
            cls[k] = (len(mk), len(pi) - len(mk), len(gj) - len(mk))
        row["det"] = {"tp": len(m), "fp": len(pb) - len(m), "fn": len(gt_boxes) - len(m),
                      "ious": [v for _, _, v in m], "cls": cls, "conf": conf}
    return row


def evaluate(split_dir, methods=("watershed",), classifiers=("luat",), engines=("opencv",), out_dir=RESULTS_DIR,
             save_vis=False, iou_thr=0.5, progress=None):
    """F07: đánh giá trên một tập dữ liệu có nhãn, ghi kết quả vào results/.
    engines: "yolo" (học sâu) và/hoặc "opencv" (truyền thống, mỗi tổ hợp methods x classifiers)."""
    from .detection import draw, get_classifier
    from .preprocessing import imwrite_unicode
    split_dir, out_dir = Path(split_dir), Path(out_dir)
    labels = load_labels(split_dir)
    if not labels:
        raise FileNotFoundError(f"Không thấy nhãn (labels.json / labels.csv / *.xml) trong {split_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = []
    if "yolo" in engines:
        configs.append(("yolo", "yolo", "yolo"))
    if "opencv" in engines:
        configs += [("opencv", m, c) for m in methods for c in classifiers]
    clfs = {c: get_classifier(c) for c in classifiers}
    for c in list(classifiers):
        if clfs[c].name != c:                          # vd. chưa có models/fruit_model.yml -> SVM tự lùi về 'luat'
            print(f"[!] Bỏ qua phân loại '{c}': chưa có mô hình (models/fruit_model.yml) hoặc thiếu cv2.ml. "
                  f"Hãy chạy 'python main.py train' trước.")
            configs = [cf for cf in configs if cf[2] != c]
    if not configs:
        raise RuntimeError("Không còn cấu hình nào để đánh giá.")
    clfs["yolo"] = type("Y", (), {"name": "yolo"})()
    rows = defaultdict(list)
    items = sorted(labels.items())
    for n, (rel, info) in enumerate(items, 1):
        path = split_dir / rel
        if not path.exists():
            continue
        img = imread_unicode(path)
        for e, m, c in configs:
            r = evaluate_image(img, info, e, m, clfs[c], iou_thr)
            r.update(file=rel, group=group_of(rel))
            rows[(m, clfs[c].name)].append(r)
            if save_vis:
                vis = draw(img, r.pop("result"))
                for _, (x, y, w, h) in (info["objects"] or []):
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
                vd = out_dir / "anh_danh_gia" / f"{m}_{clfs[c].name}"
                vd.mkdir(parents=True, exist_ok=True)
                imwrite_unicode(vd / (rel.replace("/", "__").rsplit(".", 1)[0] + ".jpg"), vis)
            else:
                r.pop("result")
        if progress:
            progress(n, len(items))

    summary = {}
    for key, rs in rows.items():
        summary[(key, "tat_ca")] = summarize(rs)
        groups = sorted({r["group"] for r in rs})
        if len(groups) > 1:                            # chỉ tách theo nhóm khi có cả ảnh tự chụp và ảnh tải về
            for g in groups:
                summary[(key, g)] = summarize([r for r in rs if r["group"] == g])

    _write_details(rows, out_dir / "evaluation_details.csv")
    global _rows_cache
    _rows_cache = rows
    text = _write_report(summary, split_dir, iou_thr, out_dir)
    _plot(summary, rows, out_dir)
    return summary, text


def _write_details(rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "nhom", "phuong_phap", "phan_loai"] + [f"thuc_{k}" for k in DISPLAY_CLASSES] +
                   [f"du_doan_{k}" for k in DISPLAY_CLASSES] + ["thuc_tong", "du_doan_tong", "sai_so", "TP", "FP", "FN", "ms"])
        for (m, c), rs in rows.items():
            for r in rs:
                d = r["det"] or {}
                w.writerow([r["file"], r["group"], m, c] + [r["gt"][k] for k in DISPLAY_CLASSES] +
                           [r["pred"][k] for k in DISPLAY_CLASSES] +
                           [r["gt_total"], r["pred_total"], r["pred_total"] - r["gt_total"],
                            d.get("tp", ""), d.get("fp", ""), d.get("fn", ""), f"{r['ms']:.1f}"])


def _fmt(v):
    return f"{v:.2f}" if isinstance(v, float) else str(v)


_rows_cache = None


def _write_report(summary, split_dir, iou_thr, out_dir):
    L = ["KẾT QUẢ ĐÁNH GIÁ PHÁT HIỆN VÀ ĐẾM TRÁI CÂY", "=" * 60,
         f"Tập dữ liệu : {split_dir}", f"Ngưỡng IoU  : {iou_thr}", ""]
    cols = ["so_anh", "MAE", "RMSE", "CountAcc_%", "Accuracy_%", "Dung_hoan_toan_%", "Acc_pm1_%", "Bias",
            "Precision_%", "Recall_%", "F1_%", "P_loai_%", "R_loai_%", "F1_loai_%", "Acc_phan_loai_%",
            "mAP50_%", "mAP50_95_%", "mIoU", "ms_per_anh"]
    cols = [c for c in cols if any(c in s for s in summary.values())]
    L.append("1. BẢNG TỔNG HỢP")
    L.append("| Tách quả | Phân loại | Nhóm ảnh | " + " | ".join(cols) + " |")
    L.append("|" + "---|" * (len(cols) + 3))
    for ((m, c), g), s in summary.items():
        L.append(f"| {m} | {c} | {g} | " + " | ".join(_fmt(s.get(k, "-")) for k in cols) + " |")
    L.append("")
    if _rows_cache:
        L.append("1b. THEO SỐ QUẢ TRONG ẢNH (Accuracy = đếm đúng tổng; Đúng hoàn toàn = đúng số lượng từng loại)")
        L.append("| Tách quả | Phân loại | Số quả/ảnh | so_anh | Accuracy_% | Dung_hoan_toan_% | Acc_pm1_% | MAE |")
        L.append("|---|---|---|---|---|---|---|---|")
        for (m, c), rs in _rows_cache.items():
            for name, lo, hi in [("1-2", 1, 2), ("3-5", 3, 5), ("6-8", 6, 8), (">8", 9, 10 ** 9)]:
                sub = [r for r in rs if lo <= r["gt_total"] <= hi]
                if not sub:
                    continue
                e = np.array([r["pred_total"] - r["gt_total"] for r in sub])
                full = np.mean([all(r["pred"][k] == r["gt"][k] for k in DISPLAY_CLASSES) for r in sub]) * 100
                L.append(f"| {m} | {c} | {name} | {len(sub)} | {np.mean(e == 0) * 100:.2f} | {full:.2f} | "
                         f"{np.mean(np.abs(e) <= 1) * 100:.2f} | {np.mean(np.abs(e)):.2f} |")
        L.append("")
    L.append("2. THEO TỪNG LOẠI QUẢ (toàn bộ ảnh)")
    for ((m, c), g), s in summary.items():
        if g != "tat_ca":
            continue
        L.append(f"\n[{m} + {c}]")
        L.append("| Loại | MAE đếm | Precision % | Recall % | F1 % | AP50 % | AP50-95 % |")
        L.append("|---|---|---|---|---|---|---|")
        for k in DISPLAY_CLASSES:
            if f"AP50_{k}_%" not in s and not s.get(f"MAE_{k}"):
                continue                                   # loại không có trong tập dữ liệu
            L.append(f"| {CLASS_INFO[k]['vi']} | {_fmt(s[f'MAE_{k}'])} | {_fmt(s.get(f'P_{k}_%', '-'))} | "
                     f"{_fmt(s.get(f'R_{k}_%', '-'))} | {_fmt(s.get(f'F1_{k}_%', '-'))} | "
                     f"{_fmt(s.get(f'AP50_{k}_%', '-'))} | {_fmt(s.get(f'AP50_95_{k}_%', '-'))} |")
        if "_confusion" in s:
            L.append("\nMa trận nhầm lẫn (hàng = thực tế, cột = dự đoán):")
            L.append("         " + "".join(f"{k:>8}" for k in DISPLAY_CLASSES))
            for k, row in zip(DISPLAY_CLASSES, s["_confusion"]):
                L.append(f"{k:>8} " + "".join(f"{v:>8}" for v in row))
    L.append("\nGhi chú: MAE/RMSE/CountAcc/Accuracy tính theo TỔNG số quả mỗi ảnh (CountAcc chặn dưới ở 0%); "
             "'Dung_hoan_toan' = ảnh đếm đúng số lượng của TỪNG loại. "
             "Precision/Recall/F1 = PHÁT HIỆN: khung dự đoán khớp khung thật IoU >= 0.5, KHÔNG xét loại quả. "
             "P_loai/R_loai/F1_loai = PHÁT HIỆN + PHÂN LOẠI: khớp IoU >= 0.5 VÀ đúng loại. "
             "'Acc_phan_loai' = tỉ lệ phân loại đúng trên các quả đã phát hiện đúng vị trí. "
             "mAP50 / mAP50-95 (chỉ số bổ sung): nội suy 101 điểm như COCO, trung bình trên các loại có trong nhãn; "
             "với OpenCV mọi khung có cùng điểm tin cậy = 1 nên đường Precision-Recall chỉ có 1 điểm.")
    text = "\n".join(L)
    (Path(out_dir) / "evaluation.txt").write_text(text, encoding="utf-8")
    with open(Path(out_dir) / "evaluation_summary.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        keys = [k for k in next(iter(summary.values())).keys() if not k.startswith("_")]
        w.writerow(["phuong_phap", "phan_loai", "nhom"] + keys)
        for ((m, c), g), s in summary.items():
            w.writerow([m, c, g] + [_fmt(s.get(k, "")) for k in keys])
    return text


def _plot(summary, rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    keys = list(rows.keys())
    names = [f"{m}\n{c}" for m, c in keys]
    groups = sorted({g for (_, g) in summary})
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(keys) + 2), 4))
    w = 0.8 / len(groups)
    for i, g in enumerate(groups):
        vals = [summary.get((k, g), {}).get("MAE", 0) for k in keys]
        bars = ax.bar(np.arange(len(keys)) + i * w, vals, w, label=g)
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(np.arange(len(keys)) + w * (len(groups) - 1) / 2)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("MAE (quả/ảnh) - càng thấp càng tốt")
    ax.set_title("Sai số đếm theo phương pháp và nhóm ảnh")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "mae_theo_phuong_phap.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4), squeeze=False)
    for ax, k in zip(axes[0], keys):
        rs = rows[k]
        for g in sorted({r["group"] for r in rs}):
            gg = [r for r in rs if r["group"] == g]
            ax.scatter([r["gt_total"] for r in gg], [r["pred_total"] for r in gg], s=25, alpha=0.7, label=g)
        mx = max([r["gt_total"] for r in rs] + [r["pred_total"] for r in rs] + [1]) + 1
        ax.plot([0, mx], [0, mx], "k--", lw=1)
        ax.set_title(f"{k[0]} + {k[1]}", fontsize=9)
        ax.set_xlabel("Số quả thực tế")
        ax.set_ylabel("Số quả đếm được")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "du_doan_vs_thuc_te.png", dpi=130)
    plt.close(fig)

    best = min(keys, key=lambda k: summary[(k, "tat_ca")]["MAE"])
    conf = summary[(best, "tat_ca")].get("_confusion")
    if conf:
        conf = np.array(conf)
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(conf, cmap="Blues")
        for i in range(len(DISPLAY_CLASSES)):
            for j in range(len(DISPLAY_CLASSES)):
                ax.text(j, i, conf[i, j], ha="center", va="center",
                        color="white" if conf[i, j] > conf.max() / 2 else "black")
        vi = [CLASS_INFO[k]["vi"] for k in DISPLAY_CLASSES]
        ax.set_xticks(range(len(DISPLAY_CLASSES)), vi)
        ax.set_yticks(range(len(DISPLAY_CLASSES)), vi)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
        ax.set_title(f"Ma trận nhầm lẫn ({best[0]} + {best[1]})", fontsize=10)
        fig.tight_layout()
        fig.savefig(Path(out_dir) / "ma_tran_nham_lan.png", dpi=130)
        plt.close(fig)


# ============================================================================ huấn luyện
def collect_samples(split_dir, iou_thr=0.4, neg_thr=0.15, progress=None, max_images=None):
    """Lấy mẫu huấn luyện: mọi vùng ứng viên do pipeline sinh ra (vùng liên thông, mảnh watershed,
    mảnh Hough). IoU với khung thật >= 0.4 -> nhãn của quả đó; IoU < 0.15 -> 'khong_phai_qua';
    ở giữa (mảnh quả, cụm quả) thì bỏ. Mẫu 'khong_phai_qua' được lấy ngẫu nhiên cho cân bằng."""
    p = PARAMS
    X, y = [], []
    labels = {k: v for k, v in load_labels(split_dir).items() if v["objects"] is not None}
    items = sorted(labels.items())
    if max_images and len(items) > max_images:          # lấy ngẫu nhiên cho nhanh (cố định seed)
        idx = np.random.default_rng(0).choice(len(items), max_images, replace=False)
        items = [items[i] for i in sorted(idx)]
    for n, (rel, info) in enumerate(items, 1):
        img = imread_unicode(Path(split_dir) / rel)
        small, s = preprocess(img, p)
        mask, hsv = object_mask(small, p)                # cùng cách tách tiền cảnh như lúc nhận diện
        if mask is None:
            mask, hsv = fruit_mask(small, p)
        min_area = p["min_area_frac"] * small.shape[0] * small.shape[1]
        regions = split_contour(mask) + split_watershed(mask, p) + split_hough(mask, small)
        gt = [(l, tuple(v * s for v in b)) for l, b in info["objects"]]
        for reg, off in regions:
            f, sp = region_features(hsv, reg, off)
            if f is None or sp[1] < min_area * 0.5:
                continue
            x, yy, w, h = sp[6]
            box = (x + off[0], yy + off[1], w, h)
            best, lab = 0.0, NEG_LABEL
            for l, b in gt:
                v = iou(box, b)
                if v > best:
                    best, lab = v, l
            if best >= iou_thr:
                X.append(f)
                y.append(ALL_LABELS.index(lab))
            elif best < neg_thr:                 # chắc chắn không phải quả
                X.append(f)
                y.append(0)
            # 0.15 <= IoU < 0.4: mảnh quả / cụm quả mơ hồ -> không dùng để học
        if progress:
            progress(n, len(items))
    X, y = np.array(X, np.float32), np.array(y, np.int32)
    # cân bằng lớp: số mẫu "không phải quả" không vượt quá tổng số mẫu quả
    neg, pos = np.where(y == 0)[0], np.where(y > 0)[0]
    if len(neg) > len(pos) > 0:
        keep = np.random.default_rng(0).choice(neg, len(pos), replace=False)
        idx = np.sort(np.concatenate([pos, keep]))
        X, y = X[idx], y[idx]
    return X, y


def train(train_dir, val_dir=None, model_path=MODEL_PATH, log=print, max_images=None, max_samples=6000):
    """train_dir: 1 thư mục hoặc danh sách thư mục (vd. dataset/train và dataset/de6/train) -> gộp mẫu."""
    dirs = [train_dir] if isinstance(train_dir, (str, Path)) else list(train_dir)
    Xs, ys = [], []
    for d in dirs:
        log(f"Lấy mẫu từ {d} ...")
        Xd, yd = collect_samples(d, max_images=max_images,
                                 progress=lambda i, n: print(f"\r  {i}/{n} ảnh", end="", flush=True))
        print()
        log(f"  {len(Xd)} mẫu")
        if len(Xd):
            Xs.append(Xd)
            ys.append(yd)
    X = np.concatenate(Xs) if Xs else np.zeros((0, 1), np.float32)
    y = np.concatenate(ys) if ys else np.zeros(0, np.int32)
    if len(X) > max_samples:                            # SVM + trainAuto chậm khi quá nhiều mẫu
        idx = np.sort(np.random.default_rng(1).choice(len(X), max_samples, replace=False))
        X, y = X[idx], y[idx]
    if len(X) == 0:
        raise ValueError("Không có mẫu huấn luyện: tập train cần nhãn khung (labels.json hoặc .xml).")
    log("Số mẫu theo lớp: " + ", ".join(f"{ALL_LABELS[k]}={v}" for k, v in sorted(Counter(y.tolist()).items())))
    clf = SVMClassifier.train(X, y)
    acc_tr = np.mean(np.array([ALL_LABELS.index(l) for l in clf.predict(X)]) == y) * 100
    log(f"Độ chính xác phân loại trên train: {acc_tr:.1f}%  (C={clf.svm.getC():.3g}, gamma={clf.svm.getGamma():.3g})")
    lines = [f"train: {len(X)} mẫu, accuracy {acc_tr:.2f}%"]
    if val_dir and Path(val_dir).exists():
        Xv, yv = collect_samples(val_dir, max_images=max_images // 3 if max_images else None)
        if len(Xv):
            pv = np.array([ALL_LABELS.index(l) for l in clf.predict(Xv)])
            acc_v = np.mean(pv == yv) * 100
            log(f"Độ chính xác phân loại trên val  : {acc_v:.1f}%  ({len(Xv)} mẫu)")
            lines.append(f"val: {len(Xv)} mẫu, accuracy {acc_v:.2f}%")
    clf.save(model_path)
    reload_model()
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    (Path(RESULTS_DIR) / "training.txt").write_text(
        "HUẤN LUYỆN BỘ PHÂN LOẠI SVM (OpenCV, kernel RBF, trainAuto 5-fold)\n"
        f"C = {clf.svm.getC():.4g}, gamma = {clf.svm.getGamma():.4g}\n" + "\n".join(lines) + "\n",
        encoding="utf-8")
    log(f"Đã lưu mô hình: {model_path}")
    return clf


# ============================================================================ gán nhãn
def _annotate_manual(view, s, classes, k, n):
    objs = []
    for c in classes:
        v = view.copy()
        for o in objs:
            x, y, w, h = o["box"]
            cv2.rectangle(v, (int(x * s), int(y * s)), (int((x + w) * s), int((y + h) * s)), (0, 255, 0), 2)
        title = f"[{k}/{n}] Khoanh tat ca qua: {c.upper()}  (ESC = xong loai nay)"
        rois = cv2.selectROIs(title, v, showCrosshair=False)
        cv2.destroyWindow(title)
        for (x, y, w, h) in rois:
            objs.append({"label": c, "box": [int(x / s), int(y / s), int(w / s), int(h / s)]})
    return objs


def annotate(split_dir, classes=None, auto=False):
    """Gán nhãn khung cho ảnh tự chụp, lưu vào <thư mục>/labels.json.
    auto=False: với mỗi ảnh, lần lượt từng loại quả: kéo chuột khoanh 1 quả -> ENTER/SPACE -> khoanh tiếp
                -> ESC khi xong loại đó.
    auto=True : YOLO gợi ý khung trước. Bấm Y/ENTER nếu đúng hết, N để khoanh lại thủ công,
                S để bỏ qua ảnh, Q để dừng (các ảnh đã xong vẫn được lưu)."""
    root = Path(split_dir)
    classes = classes or CLASSES
    path = root / "labels.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and "anh_danh_gia" not in p.parts)
    todo = [f for f in files if f.relative_to(root).as_posix() not in data]
    print(f"{len(files)} ảnh, còn {len(todo)} ảnh chưa gán nhãn.")
    yolo = None
    if auto:
        from .yolo_detector import get_yolo, yolo_status
        ok, msg = yolo_status()
        if ok:
            yolo = get_yolo()
        else:
            print("[!] Không dùng được YOLO để gợi ý:", msg, "-> gán nhãn thủ công.")
    for k, f in enumerate(todo, 1):
        img = imread_unicode(f)
        s = min(1.0, 900 / max(img.shape[:2]))
        view = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img.copy()
        objs = None
        if yolo is not None:
            from .detection import draw
            res = yolo.detect(img)
            sug = [{"label": d.label, "box": [int(v) for v in d.bbox]} for d in res.detections]
            vis = draw(img, res)
            vis = cv2.resize(vis, None, fx=s, fy=s) if s < 1 else vis
            title = f"[{k}/{len(todo)}] Y/ENTER = dung het | N = khoanh lai | S = bo qua | Q = dung"
            cv2.imshow(title, vis)
            key = -1
            while key not in (ord("y"), ord("Y"), 13, ord("n"), ord("N"), ord("s"), ord("S"), ord("q"), ord("Q")):
                key = cv2.waitKey(0) & 0xFF
            cv2.destroyWindow(title)
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                continue
            if key in (ord("y"), ord("Y"), 13):
                objs = sug
        if objs is None:
            objs = _annotate_manual(view, s, classes, k, len(todo))
        rel = f.relative_to(root).as_posix()
        data[rel] = objs
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{rel}: {dict(Counter(o['label'] for o in objs))}")
    cv2.destroyAllWindows()
    print("Đã lưu nhãn tại", path)


YOLO_ORDER = ["tao", "chuoi", "nho", "cam", "dua", "dua_hau"]          # đúng thứ tự lớp của bộ Fruit Detection
YOLO_NAMES = ["Apple", "Banana", "Grape", "Orange", "Pineapple", "Watermelon"]


def export_yolo(src_dir, out_dir):
    """Chuyển ảnh + labels.json (ảnh tự chụp) sang định dạng YOLO (images/, labels/, data.yaml)
    để gộp vào tập huấn luyện trên Colab."""
    import shutil
    src, out = Path(src_dir), Path(out_dir)
    data = json.loads((src / "labels.json").read_text(encoding="utf-8"))
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    n = 0
    for rel, objs in data.items():
        f = src / rel
        if not f.exists():
            continue
        W, H = _image_size(f)
        stem = "chup_" + rel.replace("/", "_").rsplit(".", 1)[0]
        shutil.copy(f, out / "images" / (stem + f.suffix.lower()))
        lines = []
        for o in objs:
            if o["label"] not in YOLO_ORDER:
                continue
            x, y, w, h = o["box"]
            lines.append(f"{YOLO_ORDER.index(o['label'])} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} "
                         f"{w / W:.6f} {h / H:.6f}")
        (out / "labels" / (stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        n += 1
    (out / "data.yaml").write_text("names: " + str(YOLO_NAMES) + "\nnc: 6\n", encoding="utf-8")
    print(f"Đã xuất {n} ảnh sang định dạng YOLO tại {out}")


# ============================================================================ độ đo cho 1 ảnh (giao diện)
def labels_for_image(img_path):
    """Tìm nhãn thật của 1 ảnh nếu có: YOLO (../labels/<tên>.txt), Pascal VOC (<tên>.xml cạnh ảnh)
    hoặc labels.json ở thư mục cha. Trả về [(loại, (x, y, w, h)), ...] hoặc None nếu không có nhãn."""
    p = Path(img_path)
    amap = _alias_map()
    if p.parent.name == "images":                                    # YOLO
        txt = p.parent.parent / "labels" / (p.stem + ".txt")
        if txt.exists():
            names = _yolo_names(p.parent.parent)
            W, H = _image_size(p)
            objs = []
            for line in txt.read_text(encoding="utf-8").splitlines():
                q = line.split()
                if len(q) >= 5:
                    cid = int(float(q[0]))
                    name = names[cid] if cid < len(names) else str(cid)
                    cx, cy, bw, bh = (float(v) for v in q[1:5])
                    objs.append((amap.get(str(name).lower(), str(name).lower()),
                                 (int((cx - bw / 2) * W), int((cy - bh / 2) * H), int(bw * W), int(bh * H))))
            return objs
    xml = p.with_suffix(".xml")                                       # Pascal VOC
    if xml.exists():
        objs = []
        for ob in ET.parse(xml).getroot().iter("object"):
            lab = amap.get(ob.findtext("name", "").strip().lower())
            if lab is None:
                continue
            bb = ob.find("bndbox")
            x1, y1, x2, y2 = (int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
            objs.append((lab, (x1, y1, x2 - x1, y2 - y1)))
        return objs
    for d in [p.parent, p.parent.parent, p.parent.parent.parent]:     # labels.json
        js = d / "labels.json"
        if js.exists():
            rel = p.relative_to(d).as_posix()
            data = json.loads(js.read_text(encoding="utf-8"))
            if rel in data:
                return [(o["label"], tuple(int(v) for v in o["box"])) for o in data[rel]]
    return None


def image_metrics(result, objects, iou_thr=0.5):
    """Độ đo trên 1 ảnh: so dự đoán với nhãn thật. Khớp đúng = cùng loại và IoU >= iou_thr."""
    pb = [d.bbox for d in result.detections]
    pl = [d.label for d in result.detections]
    gb = [b for _, b in objects]
    gl = [l for l, _ in objects]
    m_any = match(pb, gb, iou_thr)                                   # chỉ xét vị trí
    tp = 0
    for k in set(pl) | set(gl):
        pi = [i for i, l in enumerate(pl) if l == k]
        gj = [j for j, l in enumerate(gl) if l == k]
        tp += len(match([pb[i] for i in pi], [gb[j] for j in gj], iou_thr))
    fp, fn = len(pb) - tp, len(gb) - tp
    p, r, f1 = _prf(tp, fp, fn)
    n_gt, n_pr = len(gb), len(pb)
    return {"so_qua_that": n_gt, "so_qua_dem": n_pr, "sai_so": n_pr - n_gt,
            "count_acc": max(0.0, 1 - abs(n_pr - n_gt) / n_gt) * 100 if n_gt else (100.0 if n_pr == 0 else 0.0),
            "TP": tp, "FP": fp, "FN": fn, "precision": p * 100, "recall": r * 100, "f1": f1 * 100,
            "mean_iou": float(np.mean([v for _, _, v in m_any])) if m_any else 0.0,
            "dung_loai": sum(1 for i, j, _ in m_any if pl[i] == gl[j]), "khop_vi_tri": len(m_any),
            "gt_counts": Counter(gl)}
