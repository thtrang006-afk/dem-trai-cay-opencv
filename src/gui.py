"""
GIAO DIỆN NGƯỜI DÙNG (Tkinter) - F09, gồm 3 tab:

  Tab "Nhận diện"
    F01 Tải ảnh từ máy tính        F02 Sử dụng ảnh tự chụp (webcam)
    F03 Phát hiện trái cây          F04 Đếm tổng số quả        F05 Đếm theo từng loại
    F06 Vẽ khung và tên loại quả    F08 Lưu ảnh kết quả
  Tab "Độ đo"      F07 Hiển thị độ đo đánh giá
    - Độ đo của ẢNH ĐANG MỞ (nếu ảnh có nhãn thật: ảnh trong dataset/test)
    - Độ đo trên CẢ TẬP DỮ LIỆU (nút "Đánh giá tập dữ liệu")
  Tab "Lịch sử"    F10 Lịch sử xử lý ảnh (bấm đúp 1 dòng để xem lại)
"""
import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from .config import (CLASS_INFO, CLASSIFIERS, DATASET_DIR, DISPLAY_CLASSES, ENGINES, INPUT_DIR, METHODS,
                     RESULTS_DIR)
from .counting import clear_history, log_history, read_history, save_result, statistics_table
from .detection import draw, get_classifier
from .detection import run as run_detection   # đặt tên khác: file này cũng có hàm run() mở giao diện
from .evaluation import image_metrics, labels_for_image
from .preprocessing import imread_unicode, imwrite_unicode
from .yolo_detector import yolo_status

VIEW_W, VIEW_H = 560, 420


def to_photo(bgr, max_w=VIEW_W, max_h=VIEW_H):
    """Ảnh OpenCV (BGR) -> ảnh Tkinter. PIL/Tkinter dùng thứ tự màu RGB."""
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    im.thumbnail((max_w, max_h))
    return ImageTk.PhotoImage(im)


class FruitApp:
    def __init__(self, root):
        self.root = root
        root.title("Phát hiện và đếm trái cây - Python + OpenCV + YOLO")
        root.geometry("1240x800")
        self.img = None            # ảnh gốc (BGR)
        self.img_name = None
        self.img_path = None       # đường dẫn file (None nếu chụp webcam)
        self.result = None
        self.vis = None            # ảnh kết quả đã vẽ
        self.cam = None
        self.q = queue.Queue()

        self._build_toolbar()
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=6, pady=(0, 4))
        self._build_tab_detect()
        self._build_tab_metrics()
        self._build_tab_history()

        self.status = tk.StringVar()
        ttk.Label(root, textvariable=self.status, relief="sunken", anchor="w", padding=4).pack(fill="x", side="bottom")
        self.on_engine()
        self.refresh_history()
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ================================================================ giao diện
    def _build_toolbar(self):
        bar = ttk.Frame(self.root, padding=6)
        bar.pack(fill="x")
        ttk.Button(bar, text="Chọn ảnh", command=self.choose_image).pack(side="left", padx=2)          # F01
        ttk.Button(bar, text="Chụp webcam", command=self.open_webcam).pack(side="left", padx=2)       # F02
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Label(bar, text="Bộ nhận diện:").pack(side="left")
        self.engine = tk.StringVar(value="yolo" if yolo_status()[0] else "opencv")
        cbe = ttk.Combobox(bar, textvariable=self.engine, values=ENGINES, width=7, state="readonly")
        cbe.pack(side="left", padx=2)
        cbe.bind("<<ComboboxSelected>>", lambda e: self.on_engine())
        ttk.Label(bar, text="  Tách quả:").pack(side="left")
        self.method = tk.StringVar(value="watershed")
        self.cb_method = ttk.Combobox(bar, textvariable=self.method, values=METHODS, width=10, state="readonly")
        self.cb_method.pack(side="left", padx=2)
        ttk.Label(bar, text="  Phân loại:").pack(side="left")
        self.clf = tk.StringVar(value="luat")
        self.cb_clf = ttk.Combobox(bar, textvariable=self.clf, values=CLASSIFIERS, width=6, state="readonly")
        self.cb_clf.pack(side="left", padx=2)
        ttk.Button(bar, text="Nhận diện", command=self.run_detect).pack(side="left", padx=8)           # F03-F06
        ttk.Button(bar, text="Lưu kết quả", command=self.save).pack(side="left", padx=2)              # F08
        ttk.Button(bar, text="Đánh giá tập dữ liệu", command=self.run_evaluation).pack(side="left", padx=2)  # F07

    def _build_tab_detect(self):
        tab = ttk.Frame(self.tabs, padding=4)
        self.tabs.add(tab, text="  Nhận diện  ")
        mid = ttk.Frame(tab)
        mid.pack(fill="both", expand=True)
        left = ttk.LabelFrame(mid, text="Ảnh gốc", padding=4)
        left.pack(side="left", fill="both", expand=True, padx=3)
        self.lbl_orig = ttk.Label(left, anchor="center")
        self.lbl_orig.pack(fill="both", expand=True)
        right = ttk.LabelFrame(mid, text="Kết quả nhận diện", padding=4)
        right.pack(side="left", fill="both", expand=True, padx=3)
        self.lbl_res = ttk.Label(right, anchor="center")
        self.lbl_res.pack(fill="both", expand=True)

        bottom = ttk.Frame(tab, padding=(0, 6, 0, 0))
        bottom.pack(fill="x")
        st = ttk.LabelFrame(bottom, text="Thống kê", padding=4)
        st.pack(side="left", fill="y")
        self.tree = ttk.Treeview(st, columns=("loai", "sl", "tl"), show="headings", height=7)
        for c, t, w in (("loai", "Loại quả", 110), ("sl", "Số lượng", 90), ("tl", "Tỉ lệ", 80)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack()
        info = ttk.Frame(bottom, padding=(16, 0))
        info.pack(side="left", fill="both", expand=True)
        self.total_var = tk.StringVar(value="Tổng: -")
        ttk.Label(info, textvariable=self.total_var, font=("Segoe UI", 22, "bold")).pack(anchor="w")
        self.detail_var = tk.StringVar(value="")
        ttk.Label(info, textvariable=self.detail_var, font=("Segoe UI", 10)).pack(anchor="w")
        self.quick_metric_var = tk.StringVar(value="")
        ttk.Label(info, textvariable=self.quick_metric_var, font=("Segoe UI", 10), foreground="#1a7f37",
                  wraplength=650, justify="left").pack(anchor="w", pady=(6, 0))

    def _build_tab_metrics(self):
        tab = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(tab, text="  Độ đo  ")
        top = ttk.LabelFrame(tab, text="Độ đo của ảnh đang mở (so với nhãn thật)", padding=6)
        top.pack(fill="x")
        self.tree_img = ttk.Treeview(top, columns=("do_do", "gia_tri", "y_nghia"), show="headings", height=9)
        for c, t, w in (("do_do", "Độ đo", 170), ("gia_tri", "Giá trị", 120), ("y_nghia", "Ý nghĩa", 760)):
            self.tree_img.heading(c, text=t)
            self.tree_img.column(c, width=w, anchor="w" if c != "gia_tri" else "center")
        self.tree_img.pack(fill="x")
        self.img_metric_note = tk.StringVar(value="Mở một ảnh có nhãn (ví dụ trong dataset/test/tai_ve/images) "
                                                  "để xem độ đo của riêng ảnh đó.")
        ttk.Label(top, textvariable=self.img_metric_note, foreground="#555").pack(anchor="w", pady=(4, 0))

        bot = ttk.LabelFrame(tab, text="Độ đo trên cả tập dữ liệu (results/evaluation.txt)", padding=6)
        bot.pack(fill="both", expand=True, pady=(8, 0))
        bar = ttk.Frame(bot)
        bar.pack(fill="x")
        ttk.Button(bar, text="Đánh giá tập dữ liệu...", command=self.run_evaluation).pack(side="left")
        ttk.Button(bar, text="Mở file kết quả khác...", command=self.open_metric_file).pack(side="left", padx=6)
        self.prog = ttk.Progressbar(bar, length=260, mode="determinate")
        self.prog.pack(side="left", padx=10)
        self.txt = tk.Text(bot, wrap="none", font=("Consolas", 9), height=14)
        sy = ttk.Scrollbar(bot, orient="vertical", command=self.txt.yview)
        sx = ttk.Scrollbar(bot, orient="horizontal", command=self.txt.xview)
        self.txt.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.pack(side="right", fill="y")
        sx.pack(side="bottom", fill="x")
        self.txt.pack(fill="both", expand=True, pady=(4, 0))
        ev = RESULTS_DIR / "evaluation.txt"
        self.set_text(ev.read_text(encoding="utf-8") if ev.exists() else
                      "Chưa có kết quả đánh giá. Bấm 'Đánh giá tập dữ liệu...' và chọn thư mục dataset/test.")

    def _build_tab_history(self):
        tab = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(tab, text="  Lịch sử  ")
        bar = ttk.Frame(tab)
        bar.pack(fill="x")
        ttk.Label(bar, text="Mỗi lần nhận diện được ghi lại tự động. Bấm đúp 1 dòng để xem lại.").pack(side="left")
        ttk.Button(bar, text="Xóa lịch sử", command=self.on_clear_history).pack(side="right")
        ttk.Button(bar, text="Làm mới", command=self.refresh_history).pack(side="right", padx=4)
        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True, pady=(6, 0))
        cols = ["thoi_gian", "anh", "bo_nhan_dien"] + DISPLAY_CLASSES + ["tong", "ms"]
        heads = ["Thời gian", "Ảnh", "Bộ nhận diện"] + [CLASS_INFO[k]["vi"] for k in DISPLAY_CLASSES] + ["Tổng", "ms"]
        self.tree_hist = ttk.Treeview(body, columns=cols, show="headings")
        for c, h in zip(cols, heads):
            self.tree_hist.heading(c, text=h)
            w = 140 if c == "thoi_gian" else 200 if c == "anh" else 110 if c == "bo_nhan_dien" else 62
            self.tree_hist.column(c, width=w, anchor="w" if c in ("anh",) else "center")
        sy = ttk.Scrollbar(body, orient="vertical", command=self.tree_hist.yview)
        self.tree_hist.configure(yscrollcommand=sy.set)
        sy.pack(side="right", fill="y")
        self.tree_hist.pack(side="left", fill="both", expand=True)
        self.tree_hist.bind("<Double-1>", self.on_history_open)
        self.hist_rows = {}

    # ================================================================ tiện ích
    def set_text(self, text):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", text)
        self.txt.configure(state="disabled")

    def show(self, label, bgr):
        photo = to_photo(bgr)
        label.configure(image=photo)
        label.image = photo                                  # giữ tham chiếu, tránh bị xóa

    def on_engine(self):
        """Tách quả / Phân loại chỉ dùng cho phương pháp OpenCV truyền thống."""
        if self.engine.get() == "yolo":
            ok, msg = yolo_status()
            if not ok:
                messagebox.showwarning("YOLO", msg)
                self.engine.set("opencv")
        st = "disabled" if self.engine.get() == "yolo" else "readonly"
        self.cb_method.configure(state=st)
        self.cb_clf.configure(state=st)
        self.set_status_model()
        if self.img is not None:
            self.run_detect()

    def set_status_model(self):
        if self.engine.get() == "yolo":
            self.status.set(yolo_status()[1] + " | 6 loại: táo, chuối, nho, cam, dứa, dưa hấu.")
        elif not hasattr(cv2, "ml"):
            self.status.set("OpenCV truyền thống | thiếu module cv2.ml -> chỉ dùng được phân loại theo luật.")
        else:
            self.status.set("OpenCV truyền thống (nền trơn: tách theo màu nền; nền khác: tách màu HSV) | 6 loại: táo, chuối, nho, cam, dứa, dưa hấu.")

    def set_image(self, img, name, path=None):
        self.img, self.img_name, self.img_path, self.result, self.vis = img, name, path, None, None
        self.show(self.lbl_orig, img)                        # ảnh gốc
        self.lbl_res.configure(image="")
        self.tree.delete(*self.tree.get_children())
        self.total_var.set("Tổng: -")
        self.detail_var.set(f"{name}  ({img.shape[1]}x{img.shape[0]})")
        self.quick_metric_var.set("")

    # ================================================================ F01
    def choose_image(self):
        path = filedialog.askopenfilename(initialdir=str(INPUT_DIR) if INPUT_DIR.exists() else None,
                                          filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả", "*.*")])
        if not path:
            return
        try:
            self.set_image(imread_unicode(path), Path(path).name, Path(path))
        except IOError as e:
            messagebox.showerror("Lỗi", str(e) + "\n(Ảnh .avif / .heic: hãy lưu lại dạng .jpg rồi mở)")
            return
        self.run_detect()

    # ================================================================ F02
    def open_webcam(self):
        if self.cam is not None:
            return
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(0)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Webcam", "Không mở được webcam.")
            return
        self.cam = cap
        win = tk.Toplevel(self.root)
        win.title("Webcam - bấm 'Chụp' để lấy ảnh")
        lbl = ttk.Label(win)
        lbl.pack()
        btns = ttk.Frame(win, padding=6)
        btns.pack()
        self._frame = None

        def loop():
            if self.cam is None:
                return
            ok, frame = self.cam.read()
            if ok:
                self._frame = frame
                self.show(lbl, frame)
            win.after(30, loop)

        def close():
            if self.cam is not None:
                self.cam.release()
                self.cam = None
            win.destroy()

        def capture():
            if self._frame is None:
                return
            frame = self._frame.copy()
            close()
            name = "webcam_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
            INPUT_DIR.mkdir(parents=True, exist_ok=True)
            path = INPUT_DIR / name
            imwrite_unicode(path, frame)                     # lưu ảnh chụp vào images/input/
            self.set_image(frame, name, path)
            self.run_detect()

        ttk.Button(btns, text="Chụp", command=capture).pack(side="left", padx=4)
        ttk.Button(btns, text="Đóng", command=close).pack(side="left", padx=4)
        win.protocol("WM_DELETE_WINDOW", close)
        loop()

    # ================================================================ F03 - F06, F10
    def run_detect(self):
        if self.img is None:
            messagebox.showinfo("Thông báo", "Hãy chọn ảnh hoặc chụp ảnh trước.")
            return
        try:
            self.result = run_detection(self.img, self.engine.get(), self.method.get(), self.clf.get())   # F03
        except Exception as e:
            messagebox.showerror("Lỗi nhận diện", str(e))
            return
        self.vis = draw(self.img, self.result)                                                           # F06
        gt = labels_for_image(self.img_path) if self.img_path else None
        if gt:                                                   # có nhãn thật: vẽ thêm khung xanh lá mảnh
            for _, (x, y, w, h) in gt:
                cv2.rectangle(self.vis, (x, y), (x + w, y + h), (0, 255, 0), max(1, self.img.shape[1] // 500))
        self.show(self.lbl_res, self.vis)
        self.tree.delete(*self.tree.get_children())                                                      # F04, F05
        for name, n, pct in statistics_table(self.result):
            self.tree.insert("", "end", values=(name, n, f"{pct:.1f}%"))
        self.total_var.set(f"Tổng: {self.result.total} quả")
        how = "YOLO" if self.result.method == "yolo" else f"OpenCV ({self.result.method} + {self.result.classifier})"
        self.detail_var.set(f"{self.img_name} | {how} | {self.result.time_ms:.0f} ms")
        self.update_image_metrics(gt)                                                                    # F07
        try:
            log_history(self.img, self.result, self.img_name, self.img_path, self.vis)                  # F10
            self.refresh_history()
        except OSError:
            pass
        self.status.set("Nhận diện xong." + (" Ảnh có nhãn thật: khung xanh lá mảnh = vị trí đúng." if gt else ""))

    # ================================================================ F07: độ đo ảnh đang mở
    def update_image_metrics(self, gt):
        self.tree_img.delete(*self.tree_img.get_children())
        if not gt:
            self.quick_metric_var.set("")
            self.img_metric_note.set("Ảnh này không có nhãn thật nên không tính được độ đo. Mở ảnh trong "
                                     "dataset/test/.../images để xem độ đo của từng ảnh.")
            return
        m = image_metrics(self.result, gt)
        that = ", ".join(f"{CLASS_INFO.get(k, {'vi': k})['vi']} {v}" for k, v in m["gt_counts"].items())
        rows = [
            ("Số quả thực tế", m["so_qua_that"], f"Theo nhãn: {that}"),
            ("Số quả đếm được", m["so_qua_dem"], "Phần mềm đếm được"),
            ("Sai số đếm", f"{m['sai_so']:+d}", "Dương = đếm thừa, âm = đếm thiếu"),
            ("Count Accuracy", f"{m['count_acc']:.1f} %", "(1 - |đếm - thực| / thực) x 100%, chặn dưới 0%"),
            ("TP / FP / FN", f"{m['TP']} / {m['FP']} / {m['FN']}",
             "TP: đúng vị trí và đúng loại (IoU >= 0,5) | FP: phát hiện nhầm | FN: bỏ sót"),
            ("Precision", f"{m['precision']:.1f} %", "Trong các quả phần mềm báo, bao nhiêu % là đúng"),
            ("Recall", f"{m['recall']:.1f} %", "Trong các quả thật, phần mềm tìm được bao nhiêu %"),
            ("F1-score", f"{m['f1']:.1f} %", "Trung bình điều hòa của Precision và Recall"),
            ("IoU trung bình", f"{m['mean_iou']:.2f}", "Mức trùng khớp giữa khung dự đoán và khung thật (0-1)"),
        ]
        for r in rows:
            self.tree_img.insert("", "end", values=r)
        self.img_metric_note.set(f"Ảnh: {self.img_name}. Trên ảnh kết quả, khung xanh lá mảnh là vị trí quả thật.")
        self.quick_metric_var.set(f"So với nhãn thật: thực tế {m['so_qua_that']} quả, sai số {m['sai_so']:+d}, "
                                  f"Count Accuracy {m['count_acc']:.0f}%, Precision {m['precision']:.0f}%, "
                                  f"Recall {m['recall']:.0f}% (xem tab Độ đo)")

    # ================================================================ F08
    def save(self):
        if self.result is None:
            messagebox.showinfo("Thông báo", "Chưa có kết quả để lưu.")
            return
        out = save_result(self.img, self.result, self.img_name)
        self.status.set(f"Đã lưu ảnh: {out}  |  thống kê: {RESULTS_DIR / 'statistics.csv'}")

    # ================================================================ F07: đánh giá cả tập
    def run_evaluation(self):
        d = filedialog.askdirectory(title="Chọn tập dữ liệu có nhãn (mặc định: dataset/test)",
                                    initialdir=str(DATASET_DIR / "test"))
        if not d:
            return
        method, clf, engine = self.method.get(), self.clf.get(), self.engine.get()
        self.tabs.select(1)
        self.set_text(f"Đang đánh giá {d}\nBộ nhận diện: {engine}"
                      + ("" if engine == "yolo" else f" ({method} + {clf})") + "\n...")
        self.prog["value"] = 0

        def work():
            from .evaluation import evaluate
            try:
                _, text = evaluate(d, methods=(method,), classifiers=(clf,), engines=(engine,),
                                   progress=lambda i, n: self.q.put(("progress", i, n)))
                self.q.put(("done", text))
            except Exception as e:                    # báo lỗi về luồng giao diện
                self.q.put(("error", str(e)))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(100, self.poll)

    def poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "progress":
                    self.prog["maximum"] = msg[2]
                    self.prog["value"] = msg[1]
                    self.status.set(f"Đang đánh giá... {msg[1]}/{msg[2]} ảnh")
                elif msg[0] == "done":
                    self.status.set(f"Đánh giá xong. Kết quả lưu tại {RESULTS_DIR}")
                    self.set_text(msg[1])
                    return
                else:
                    self.status.set("Lỗi đánh giá.")
                    self.set_text("Lỗi: " + msg[1])
                    messagebox.showerror("Lỗi", msg[1])
                    return
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def open_metric_file(self):
        path = filedialog.askopenfilename(initialdir=str(RESULTS_DIR), filetypes=[("Văn bản", "*.txt *.md *.csv")])
        if path:
            self.set_text(Path(path).read_text(encoding="utf-8", errors="replace"))

    # ================================================================ F10: lịch sử
    def refresh_history(self):
        self.tree_hist.delete(*self.tree_hist.get_children())
        self.hist_rows = {}
        for r in read_history():
            engine = r.get("bo_nhan_dien", "")
            if r.get("chi_tiet"):
                engine += f" ({r['chi_tiet']})"
            vals = [r.get("thoi_gian", ""), r.get("anh", ""), engine] + \
                   [r.get(k, "0") for k in DISPLAY_CLASSES] + [r.get("tong", ""), r.get("ms", "")]
            iid = self.tree_hist.insert("", "end", values=vals)
            self.hist_rows[iid] = r

    def on_history_open(self, event):
        sel = self.tree_hist.selection()
        if not sel:
            return
        r = self.hist_rows.get(sel[0], {})
        path = Path(r.get("anh_ket_qua", ""))
        if not path.exists():
            messagebox.showinfo("Lịch sử", "Không còn ảnh kết quả của lần xử lý này.")
            return
        win = tk.Toplevel(self.root)
        win.title(f"{r.get('thoi_gian', '')} - {r.get('anh', '')} - tổng {r.get('tong', '')} quả")
        photo = to_photo(imread_unicode(path), 900, 700)
        lbl = ttk.Label(win, image=photo)
        lbl.image = photo
        lbl.pack(padx=6, pady=6)
        src = r.get("nguon", "")
        if src and src != "webcam" and Path(src).exists():
            def reopen():
                win.destroy()
                self.tabs.select(0)
                self.set_image(imread_unicode(src), Path(src).name, Path(src))
                self.run_detect()
            ttk.Button(win, text="Mở lại ảnh gốc để nhận diện", command=reopen).pack(pady=(0, 6))

    def on_clear_history(self):
        if messagebox.askyesno("Xóa lịch sử", "Xóa toàn bộ lịch sử xử lý ảnh? Không thể hoàn tác."):
            clear_history()
            self.refresh_history()

    def on_close(self):
        if self.cam is not None:
            self.cam.release()
        self.root.destroy()


def run():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    FruitApp(root)
    root.mainloop()
