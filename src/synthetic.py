"""
SINH DỮ LIỆU TỔNG HỢP có nhãn (táo, cam, chuối) - bộ sinh ảnh vẽ đơn giản, CHỈ để thử nhanh chương trình.
(Tập đánh giá chính là tập dễ 6 loại ghép từ Fruits-360: dataset/de6.)
KHÔNG thay thế ảnh thật trong báo cáo.

Mỗi tập (train / val / test) gồm 2 nhóm mô phỏng:
  chup/   : ảnh lớn, nền gỗ / vải / gạch, ánh sáng lệch, nhiễu cảm biến, hơi mờ
  tai_ve/ : ảnh nhỏ, nền sáng đồng đều, nén JPEG chất lượng thấp
Nhãn: dataset/<tập>/labels.json  {"chup/img_000.jpg": [{"label": "cam", "box": [x, y, w, h]}, ...]}
"""
import json
from pathlib import Path

import cv2
import numpy as np

BASE_COLOR = {          # BGR
    "tao":   (35, 35, 190),
    "cam":   (20, 130, 245),
    "chuoi": (45, 205, 230),
    "chanh": (40, 200, 225),   # chanh vàng
}


def _background(h, w, kind, rng):
    xs = np.linspace(0, 1, w)[None, :]
    ys = np.linspace(0, 1, h)[:, None]
    base = np.zeros((h, w, 3), np.float32)
    if kind == "wood":
        base[:] = (75, 100, 130)
        base += (np.sin((xs * 30 + np.sin(ys * 7) * 0.8) * np.pi) * 15)[..., None]
    elif kind == "fabric":
        base[:] = rng.choice([(150, 140, 130), (170, 120, 90), (110, 110, 110)])
        base += rng.normal(0, 10, (h, w, 1))
    elif kind == "tile":
        base[:] = (200, 205, 210)
        step = int(min(h, w) / 5)
        base[::step, :] = (120, 120, 120)
        base[:, ::step] = (120, 120, 120)
    else:
        base[:] = rng.integers(215, 245)
    return base


def _shape_mask(h, w, kind, cx, cy, r, rng):
    m = np.zeros((h, w), np.uint8)
    ang = float(rng.uniform(0, 180))
    if kind in ("tao", "cam"):
        cv2.ellipse(m, (int(cx), int(cy)), (int(r * rng.uniform(0.95, 1.05)), int(r * rng.uniform(0.92, 1.0))),
                    ang, 0, 360, 255, -1)
    elif kind == "chanh":
        a, b = r * 1.15, r * 0.85
        cv2.ellipse(m, (int(cx), int(cy)), (int(a), int(b)), ang, 0, 360, 255, -1)
        t = np.deg2rad(ang)
        for sgn in (-1, 1):                      # 2 đầu nhọn
            px, py = cx + sgn * a * np.cos(t), cy + sgn * a * np.sin(t)
            cv2.circle(m, (int(px), int(py)), max(2, int(r * 0.18)), 255, -1)
    else:  # chuối: dải cong, dày ở giữa
        L = r * 4.2
        t = np.linspace(0, 1, 40)
        bend = rng.uniform(0.25, 0.45) * L
        x = (t - 0.5) * L
        y = -bend * (1 - (2 * t - 1) ** 2)
        width = r * 0.55 * np.sin(np.pi * np.clip(t, 0.04, 0.96)) ** 0.6 + 2
        dx, dy = np.gradient(x), np.gradient(y)
        nrm = np.hypot(dx, dy)
        nx, ny = -dy / nrm, dx / nrm
        top = np.stack([x + nx * width, y + ny * width], 1)
        bot = np.stack([x - nx * width, y - ny * width], 1)[::-1]
        poly = np.vstack([top, bot])
        th = np.deg2rad(ang)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        poly = poly @ R.T + [cx, cy + bend / 2]
        cv2.fillPoly(m, [poly.astype(np.int32)], 255)
    return m


def _paint(img, m, kind, rng):
    if not m.any():
        return
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    shade = 0.55 + 0.5 * np.sqrt(d / max(1e-6, d.max()))
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean(), ys.mean()
    rr = np.sqrt(m.sum() / 255 / np.pi)
    yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]].astype(np.float32)
    spec = np.exp(-(((xx - (cx - 0.35 * rr)) ** 2 + (yy - (cy - 0.4 * rr)) ** 2) / (2 * (0.15 * rr) ** 2)))
    base = BASE_COLOR[kind]
    if kind == "tao" and rng.random() < 0.4:          # 40% táo xanh
        base = (35, 205, 170)
    col = np.array(base, np.float32) * rng.uniform(0.88, 1.08)
    fruit = col[None, None, :] * shade[..., None] + spec[..., None] * 70
    if kind == "tao":       # vệt vàng nhẹ trên táo
        blush = np.exp(-(((xx - (cx + 0.4 * rr)) ** 2 + (yy - (cy + 0.3 * rr)) ** 2) / (2 * (0.35 * rr) ** 2)))
        fruit += blush[..., None] * np.array([0, 60, 20], np.float32)
    sel = m > 0
    img[sel] = fruit[sel]
    if kind == "chuoi":      # 2 đầu nâu
        idx = np.argsort(xs * 0 + (xs - cx) ** 2 + (ys - cy) ** 2)[-max(1, len(xs) // 40):]
        img[ys[idx], xs[idx]] = (30, 50, 70)
    elif kind in ("tao", "cam"):
        cv2.circle(img, (int(cx), int(cy - rr * 0.85)), max(2, int(rr * 0.07)), (30, 60, 40), -1)


def make_image(rng, group, kinds=("tao", "cam", "chuoi")):
    if group == "chup":
        h, w = int(rng.integers(900, 1200)), int(rng.integers(1200, 1600))
        img = _background(h, w, str(rng.choice(["wood", "fabric", "tile"])), rng)
    else:
        h, w = int(rng.integers(450, 600)), int(rng.integers(550, 800))
        img = _background(h, w, "plain", rng)
    n = int(rng.integers(1, 11))
    r_base = min(h, w) * rng.uniform(0.055, 0.085)
    placed, labels = [], []
    tries = 0
    while len(placed) < n and tries < 3000:
        tries += 1
        kind = str(rng.choice(kinds, p=[0.3, 0.3, 0.15, 0.25]))
        r = r_base * rng.uniform(0.85, 1.15)
        reach = r * (2.4 if kind == "chuoi" else 1.25)
        cx, cy = rng.uniform(reach, w - reach), rng.uniform(reach, h - reach)
        ok = True
        for (px, py, pr, pk) in placed:
            dist = np.hypot(cx - px, cy - py)
            limit = 0.85 * (r + pr) if kind != "chuoi" and pk != "chuoi" else 1.05 * (reach + pr * (2.4 if pk == "chuoi" else 1.25))
            if dist < limit:
                ok = False
                break
        if not ok:
            continue
        m = _shape_mask(h, w, kind, cx, cy, r, rng)
        ys, xs = np.nonzero(m)
        if not len(xs) or xs.min() < 2 or ys.min() < 2 or xs.max() > w - 3 or ys.max() > h - 3:
            continue
        placed.append((cx, cy, r, kind))
        _paint(img, m, kind, rng)
        labels.append({"label": kind, "box": [int(xs.min()), int(ys.min()),
                                              int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]})
    if group == "chup":
        g = np.linspace(rng.uniform(0.55, 0.75), 1.1, w)[None, :, None]
        if rng.random() < 0.5:
            g = g[:, ::-1]
        img = np.clip(img * g + rng.normal(0, 7, img.shape), 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0)
    else:
        img = np.clip(img, 0, 255).astype(np.uint8)
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 60))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, labels


def generate(dataset_dir, sizes=None, seed=0):
    """sizes: {tập: số ảnh mỗi nhóm}. Mặc định train 30+30, val 10+10, test 20+20."""
    sizes = sizes or {"train": 30, "val": 10, "test": 20}
    rng = np.random.default_rng(seed)
    for split, n in sizes.items():
        root = Path(dataset_dir) / split
        labels = {}
        for group in ("chup", "tai_ve"):
            (root / group).mkdir(parents=True, exist_ok=True)
            for i in range(n):
                img, lab = make_image(rng, group)
                rel = f"{group}/{split}_{group}_{i:03d}.jpg"
                cv2.imwrite(str(root / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                labels[rel] = lab
        (root / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
        print(f"{split}: {len(labels)} ảnh")
