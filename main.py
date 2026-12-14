"""
CHƯƠNG TRÌNH PHÁT HIỆN VÀ ĐẾM TRÁI CÂY TRONG ẢNH (Python + OpenCV)

Cách dùng:
  python main.py                         Mở giao diện (đủ CN01 - CN10)
  python main.py detect                  Nhận diện mọi ảnh trong images/input -> images/output + results/statistics.csv
                                         (mặc định dùng YOLO nếu có models/fruit_model.pt; --engine opencv để dùng cách truyền thống)
  python main.py detect anh.jpg --show   Nhận diện 1 ảnh và hiện cửa sổ kết quả
  python main.py train                   Huấn luyện bộ phân loại từ dataset/train (kiểm tra trên dataset/val)
  python main.py evaluate                Đánh giá trên dataset/test -> results/evaluation.txt
  python main.py evaluate --all          So sánh YOLO với OpenCV truyền thống (3 cách tách quả x 2 cách phân loại)
  python main.py annotate dataset/test/chup [--auto]   Gán nhãn ảnh tự chụp (--auto: YOLO gợi ý khung trước)
  python main.py export-yolo dataset/train/chup out    Xuất ảnh tự chụp đã gán nhãn sang định dạng YOLO
  python main.py export-onnx                           Xuất models/fruit_model.pt -> fruit_model.onnx (chạy YOLO bằng cv2.dnn)
  python main.py make-data               Sinh bộ ảnh tổng hợp có nhãn vào dataset/ (để chạy thử)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import CLASSIFIERS, DATASET_DIR, ENGINES, INPUT_DIR, METHODS, OUTPUT_DIR, RESULTS_DIR  # noqa: E402


def default_engine():
    from src.yolo_detector import yolo_status
    return "yolo" if yolo_status()[0] else "opencv"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def cmd_detect(args):
    import cv2
    from src.counting import format_table, save_result
    from src.detection import draw, run
    from src.preprocessing import imread_unicode

    src = Path(args.input) if args.input else INPUT_DIR
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
    if not files:
        print(f"Không có ảnh trong {src}. Hãy chép ảnh vào images/input/")
        return
    for f in files:
        img = imread_unicode(f)
        res = run(img, args.engine or default_engine(), args.method, args.classifier)
        out = save_result(img, res, f.name)
        print(f"\n== {f.name}  ({res.time_ms:.0f} ms)  -> {out.name}")
        print(format_table(res))
        if args.show:
            vis = draw(img, res)
            s = min(1.0, 900 / max(vis.shape[:2]))
            cv2.imshow("Ket qua (nhan phim bat ky)", cv2.resize(vis, None, fx=s, fy=s))
            cv2.imshow("Mat na", res.mask)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    print(f"\nẢnh kết quả: {OUTPUT_DIR}\nThống kê   : {RESULTS_DIR / 'statistics.csv'}")


def cmd_train(args):
    from src.evaluation import train
    train(args.train, args.val, max_images=args.max_images)


def cmd_evaluate(args):
    from src.evaluation import evaluate
    methods = METHODS if args.all else (args.method,)
    clfs = CLASSIFIERS if args.all else (args.classifier,)
    if args.all:
        engines = ("yolo", "opencv") if default_engine() == "yolo" else ("opencv",)
    else:
        engines = (args.engine or default_engine(),)
    _, text = evaluate(args.dataset, methods, clfs, engines=engines, save_vis=args.save_vis,
                       progress=lambda i, n: print(f"\r  {i}/{n} ảnh", end="", flush=True))
    print("\n" + text)
    print(f"\nĐã lưu: {RESULTS_DIR / 'evaluation.txt'}, evaluation_summary.csv, evaluation_details.csv, biểu đồ .png")


def cmd_annotate(args):
    from src.evaluation import annotate
    annotate(args.folder, auto=args.auto)


def cmd_export_onnx(args):
    from src.yolo_detector import export_onnx
    print("Đã xuất:", export_onnx())


def cmd_export_yolo(args):
    from src.evaluation import export_yolo
    export_yolo(args.folder, args.out)


def cmd_make_data(args):
    from src.synthetic import generate
    generate(DATASET_DIR, {"train": args.train, "val": args.val, "test": args.test}, seed=args.seed)


def main():
    ap = argparse.ArgumentParser(description="Phát hiện và đếm trái cây (Python + OpenCV)")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("detect", help="Nhận diện ảnh")
    p.add_argument("input", nargs="?", help="Ảnh hoặc thư mục (mặc định images/input)")
    p.add_argument("--engine", choices=ENGINES, help="yolo (mặc định nếu có models/fruit_model.pt) hoặc opencv")
    p.add_argument("--method", default="watershed", choices=METHODS)
    p.add_argument("--classifier", default="luat", choices=CLASSIFIERS)
    p.add_argument("--show", action="store_true")
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("train", help="Huấn luyện bộ phân loại SVM")
    p.add_argument("--train", nargs="+", default=[str(DATASET_DIR / "train"), str(DATASET_DIR / "de6" / "train")],
                   help="1 hoặc nhiều thư mục train (gộp mẫu)")
    p.add_argument("--val", default=str(DATASET_DIR / "val"))
    p.add_argument("--max-images", type=int, default=None, help="Chỉ lấy ngẫu nhiên N ảnh (cho nhanh)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="Đánh giá bằng các độ đo")
    p.add_argument("dataset", nargs="?", default=str(DATASET_DIR / "test"))
    p.add_argument("--engine", choices=ENGINES, help="yolo hoặc opencv (mặc định: yolo nếu có mô hình)")
    p.add_argument("--method", default="watershed", choices=METHODS)
    p.add_argument("--classifier", default="luat", choices=CLASSIFIERS)
    p.add_argument("--all", action="store_true", help="So sánh mọi tổ hợp phương pháp")
    p.add_argument("--save-vis", action="store_true", help="Lưu ảnh có khung vào results/anh_danh_gia/")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("annotate", help="Khoanh khung gán nhãn")
    p.add_argument("folder", nargs="?", default=str(DATASET_DIR / "test" / "chup"))
    p.add_argument("--auto", action="store_true", help="YOLO gợi ý khung trước, chỉ cần bấm Y nếu đúng")
    p.set_defaults(func=cmd_annotate)

    p = sub.add_parser("export-onnx", help="Xuất models/fruit_model.pt sang .onnx để chạy YOLO bằng OpenCV DNN")
    p.set_defaults(func=cmd_export_onnx)

    p = sub.add_parser("export-yolo", help="Xuất ảnh tự chụp đã gán nhãn sang định dạng YOLO")
    p.add_argument("folder")
    p.add_argument("out")
    p.set_defaults(func=cmd_export_yolo)

    p = sub.add_parser("make-data", help="Sinh dữ liệu tổng hợp")
    p.add_argument("--train", type=int, default=30, help="Số ảnh mỗi nhóm (chup, tai_ve) của tập train")
    p.add_argument("--val", type=int, default=10)
    p.add_argument("--test", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_make_data)

    args = ap.parse_args()
    if args.cmd is None:
        from src.gui import run
        run()
    else:
        args.func(args)


if __name__ == "__main__":
    main()
