# Phát hiện và đếm trái cây trong ảnh (Python + OpenCV + YOLO)

Hai bộ nhận diện:
- **YOLO (chính):** mô hình học sâu huấn luyện trên Google Colab (notebook `buoc1_huan_luyen_yolo.ipynb`),
  nhận 6 loại quả: táo, chuối, nho, cam, dứa, dưa hấu. File mô hình: `models/fruit_model.pt`.
- **OpenCV truyền thống (để so sánh):** tách màu HSV + morphology + watershed/Hough + luật/SVM,
  chỉ phân biệt táo, cam, chuối, chanh.

## Cấu trúc thư mục

```
XU_LY_ANH/
├── main.py                  Chương trình chính (giao diện + các lệnh)
├── requirements.txt
├── images/
│   ├── input/               Ảnh cần nhận diện (chép ảnh vào đây)
│   └── output/              Ảnh kết quả đã khoanh khung
├── src/
│   ├── config.py            Loại quả, ngưỡng màu HSV, tham số
│   ├── preprocessing.py     Tiền xử lý: resize, CLAHE, làm mịn, phân đoạn màu HSV, morphology
│   ├── detection.py         Phát hiện + tách quả dính nhau + phân loại (SVM / luật)
│   ├── counting.py          Đếm, bảng thống kê, lưu kết quả
│   ├── evaluation.py        Độ đo đánh giá, huấn luyện, gán nhãn
│   ├── gui.py               Giao diện Tkinter
│   └── synthetic.py         Sinh ảnh tổng hợp có nhãn (để chạy thử)
├── dataset/
│   ├── train/  val/  test/  Mỗi tập có chup/, tai_ve/ và labels.json
├── models/
│   └── fruit_model.yml      Bộ phân loại SVM của OpenCV đã huấn luyện
├── results/
│   ├── statistics.csv       Thống kê số quả mỗi lần nhận diện
│   ├── evaluation.txt       Báo cáo độ đo
│   └── ...                  evaluation_summary.csv, evaluation_details.csv, training.txt, biểu đồ .png
└── report/                  Báo cáo .docx và slide .pptx
```

## Cài đặt

```bash
python -m pip install -r requirements.txt
```
Nên dùng Python 3.10–3.12. Nếu báo `No module named 'cv2'`, hãy cài bằng đúng `python.exe` mà VS Code đang dùng.

## Chạy

| Lệnh | Việc làm |
|---|---|
| `python main.py` | Mở giao diện; chọn "Bộ nhận diện": yolo hoặc opencv |
| `python main.py detect` | Nhận diện mọi ảnh trong `images/input/` |
| `python main.py detect anh.jpg --show` | Nhận diện 1 ảnh, hiện cửa sổ kết quả và mặt nạ |
| `python main.py train` | Huấn luyện bộ phân loại từ `dataset/train`, kiểm tra trên `dataset/val` |
| `python main.py evaluate` | Đánh giá trên `dataset/test` |
| `python main.py evaluate --all --save-vis` | So sánh 3 cách tách × 2 cách phân loại, lưu ảnh minh họa |
| `python main.py annotate dataset/test` | Khoanh khung gán nhãn cho ảnh thật |
| `python main.py make-data` | Sinh lại bộ ảnh tổng hợp vào `dataset/` |

Tùy chọn chung: `--engine yolo|opencv` (mặc định yolo nếu có `models/fruit_model.pt`);
riêng opencv: `--method contour|watershed|hough`, `--classifier svm|luat`.

Đánh giá đọc được 3 dạng nhãn: `labels.json` (từ `annotate`), Pascal VOC `.xml`, và YOLO (`images/` + `labels/*.txt` + `data.yaml`).
Độ đo: Precision, Recall, F1, IoU, mAP50, mAP50-95, MAE, RMSE, Count Accuracy, tỉ lệ đếm đúng, thời gian.

## Chức năng

| Mã | Chức năng | Ở đâu |
|---|---|---|
| F01 | Tải ảnh từ máy tính | Nút "Chọn ảnh" |
| F02 | Sử dụng ảnh tự chụp | Nút "Chụp webcam" (ảnh chụp lưu vào `images/input/`), hoặc chọn ảnh chụp bằng điện thoại |
| F03 | Phát hiện trái cây | YOLO (`src/yolo_detector.py`) hoặc OpenCV (`src/detection.py`) |
| F04 | Đếm tổng số quả | Dòng "Tổng: x quả" |
| F05 | Đếm theo từng loại quả | Bảng "Thống kê" |
| F06 | Vẽ khung và tên loại quả | Khung "Kết quả nhận diện" (tên tiếng Việt + độ tin cậy) |
| F07 | Hiển thị độ đo đánh giá | Tab "Độ đo": độ đo của ảnh đang mở (nếu có nhãn) và của cả tập dữ liệu |
| F08 | Lưu ảnh kết quả | Nút "Lưu kết quả" → `images/output/` + `results/statistics.csv` |
| F09 | Giao diện người dùng | `python main.py` (Tkinter) |
| F10 | Lịch sử xử lý ảnh | Tab "Lịch sử" (`results/history.csv`, ảnh thu nhỏ trong `results/history/`), bấm đúp để xem lại |

## Thay dữ liệu tổng hợp bằng ảnh thật

1. Xóa ảnh tổng hợp trong `dataset/train`, `dataset/val`, `dataset/test`.
2. Chép ảnh thật vào `chup/` (tự chụp) và `tai_ve/` (tải trên mạng) của từng tập. Gợi ý: train 60%, val 20%, test 20%.
3. Gán nhãn: `python main.py annotate dataset/train` (làm tương tự với val, test). Với mỗi ảnh, chương trình lần lượt hỏi từng loại quả: kéo chuột khoanh 1 quả, nhấn ENTER, khoanh tiếp; nhấn ESC khi xong loại đó.
   - Có thể dùng bộ Kaggle *Fruit Images for Object Detection* (táo, chuối, cam, đã có nhãn `.xml`): chép ảnh kèm file xml vào thư mục là đọc được ngay.
4. `python main.py train` rồi `python main.py evaluate --all --save-vis`.
5. Nếu màu quả thật lệch khỏi ngưỡng, chỉnh `COLOR_RANGES` trong `src/config.py`.

## Cách hoạt động

1. **Tiền xử lý:** resize cạnh dài ≤ 800 px, CLAHE trên kênh L (LAB), Gaussian 5×5.
2. **Phân đoạn màu HSV:** hợp các dải màu đỏ, cam, vàng, xanh. Khử nền cùng màu bằng màu viền ảnh và ngưỡng Otsu trên kênh S. Sau đó opening, closing, lấp lỗ.
3. **Phân loại từng vùng liên thông:** vùng là chuối thì giữ nguyên.
4. **Tách quả tròn dính nhau:** contour (không tách), watershed (distance transform + marker) hoặc Hough Circle.
5. **Phân loại từng mảnh bằng SVM:** đặc trưng 25 chiều gồm histogram H, trung bình S/V, độ tròn, tỉ lệ cạnh, độ đặc, độ phủ. Lớp "không phải quả" bị loại bỏ.
6. **Đếm, vẽ khung, thống kê.**
