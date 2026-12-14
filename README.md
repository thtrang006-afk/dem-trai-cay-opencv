# Phát hiện và đếm trái cây trong ảnh – Python + OpenCV

Đề tài học phần Xử lý ảnh: phần mềm có giao diện, nhận ảnh từ máy tính hoặc webcam, **phát hiện, đếm tổng và đếm theo
từng loại** 6 loại quả: táo, chuối, nho, cam, dứa, dưa hấu.

## Kết quả chính

Tập dễ 6 loại quả (`dataset/de6/test`: 100 ảnh, 309 quả, nền trơn, quả không chồng nhau):

| Phương pháp | Đúng hoàn toàn* | Đếm đúng tổng | F1 theo loại | Phân loại đúng |
|---|---|---|---|---|
| **OpenCV: contour + SVM** | **100%** | 100% | 100% | 100% |
| **OpenCV: contour + luật** | **93%** | 100% | 97,7% | 97,7% |
| YOLO11n (huấn luyện trên ảnh Kaggle) | 30% | 42% | 70,1% | 84,7% |

\* Đúng hoàn toàn = ảnh đếm đúng số lượng của **từng** loại quả. Chi tiết: `report/report.docx`, `report/presentation.pptx`.

**Ảnh tự chụp** (`dataset/test/chup`: 12 ảnh test, 50 quả; táo, chuối, cam trên vải trắng; 4 điều kiện ánh sáng):

| Điều kiện | Số ảnh | Watershed + SVM: đúng hoàn toàn | Watershed + luật |
|---|---|---|---|
| A. Ánh sáng thường | 5 | **100%** | 20% |
| B. Dư sáng | 1 | 0% | 0% |
| C. Thiếu sáng | 2 | **100%** | 0% |
| D. Nắng gắt, bóng đổ | 4 | 75% | 50% |
| **Tất cả** | 12 | **83,3%** (đếm đúng tổng 91,7%, phân loại đúng 98%) | 25% |

Phần mềm trước khi cải tiến chỉ đạt 8,3%. Kết quả đầy đủ: `results/danh_gia_anh_tu_chup/evaluation.txt`
(tập dễ: `results/danh_gia_tap_de/`). Khuyến nghị khi chụp: nền trắng/xám không màu, ánh sáng trong nhà đều,
chụp thẳng từ trên xuống, các quả cách nhau vài cm.

## Phương pháp

- **OpenCV truyền thống (trọng tâm):** CLAHE + lọc Gauss → tách quả khỏi nền (nền trơn tuyệt đối: khoảng cách màu LAB
  tới màu nền + Otsu; nền trắng/xám nhăn, có bóng: **ngưỡng Otsu trên kênh S**; nền khác: dải màu HSV) → phép mở/đóng, lấp lỗ → contour / watershed / Hough → đặc trưng 28 chiều
  (lược đồ màu H, S, V, độ tròn, tỉ lệ cạnh, độ đặc, độ sần Laplacian, kích thước) → phân loại bằng **luật** hoặc **SVM (cv2.ml)**.
- **YOLO11n (đối chứng):** huấn luyện trên Google Colab; chạy bằng mô-đun `cv2.dnn` của OpenCV nếu có `models/fruit_model.onnx`.

## Cấu trúc thư mục

```
XU_LY_ANH/
├── main.py                 Chương trình chính: giao diện + các lệnh
├── kiem_tra_nhan.py        Kiểm tra tên lớp thống nhất giữa config, luật, SVM, YOLO, nhãn dữ liệu
├── tang_cuong_anh.py       Tăng cường dữ liệu theo độ sáng cho ảnh tự chụp (tập train)
├── requirements.txt
├── src/
│   ├── config.py           6 loại quả, dải màu HSV, tham số
│   ├── preprocessing.py    Đọc/ghi ảnh, resize, CLAHE, Gauss, tách nền, hình thái học
│   ├── detection.py        Tách quả (contour/watershed/Hough), đặc trưng, luật, SVM, vẽ kết quả
│   ├── yolo_detector.py    YOLO chạy bằng cv2.dnn (ONNX) hoặc Ultralytics
│   ├── counting.py         Đếm, thống kê, lưu kết quả, lịch sử
│   ├── evaluation.py       Đọc nhãn, độ đo, huấn luyện SVM, gán nhãn
│   ├── gui.py              Giao diện Tkinter
│   └── synthetic.py        Sinh ảnh vẽ đơn giản để thử nhanh
├── models/
│   ├── fruit_model.yml     SVM (OpenCV) đã huấn luyện
│   └── fruit_model.pt      YOLO11n (+ fruit_model.onnx nếu đã xuất)
├── dataset/
│   ├── de6/                Tập dễ 6 loại: train/ (200 ảnh), test/ (100 ảnh), data.yaml – định dạng YOLO
│   ├── train/tai_ve/       192 ảnh thật nền trắng (nhãn Pascal VOC)
│   ├── train/chup/         10 ảnh tự chụp dùng để huấn luyện + labels.json
│   ├── train/chup_tang_cuong/  50 ảnh tăng cường độ sáng (tạo bằng tang_cuong_anh.py)
│   ├── test/chup/          12 ảnh tự chụp để đánh giá, chia theo điều kiện: A_anh_sang_thuong/, B_du_sang/,
│   │                       C_thieu_sang/, D_nang_gat_bong_do/ + labels.json
│   └── test/tai_ve/        Ảnh thử nghiệm (nhãn YOLO hoặc VOC)
├── images/input/           Ảnh để nhận diện
├── results/                evaluation.txt, training.txt, biểu đồ
├── notebooks/              Notebook Colab: huấn luyện YOLO, tạo tập dễ
└── report/                 report.docx, presentation.pptx
```

## Cài đặt và chạy

```bash
python -m pip install -r requirements.txt
python main.py                                   # mở giao diện
```

| Lệnh | Việc làm |
|---|---|
| `python main.py` | Giao diện: chọn ảnh/webcam, chọn bộ nhận diện (opencv/yolo), cách tách quả, cách phân loại |
| `python main.py detect anh.jpg --engine opencv --method contour --classifier svm --show` | Nhận diện 1 ảnh |
| `python main.py evaluate dataset/de6/test --all` | Chấm điểm YOLO + 6 tổ hợp OpenCV, ghi `results/evaluation.txt` |
| `python tang_cuong_anh.py` | Tạo 5 bản tăng cường độ sáng cho mỗi ảnh trong `dataset/train/chup` |
| `python main.py train` | Huấn luyện lại SVM trên `dataset/train` (ảnh tải về + tự chụp + tăng cường) và `dataset/de6/train` |
| `python main.py evaluate dataset/test/chup --all` | Chấm điểm ảnh tự chụp, tách theo từng điều kiện ánh sáng |
| `python main.py annotate thu_muc_anh --auto` | Gán nhãn khung cho ảnh tự chụp (YOLO gợi ý trước) |
| `python main.py export-onnx` | Xuất `fruit_model.pt` → `fruit_model.onnx` để chạy YOLO bằng cv2.dnn |
| `python kiem_tra_nhan.py dataset/de6/test` | Kiểm tra tính thống nhất của tên lớp |

## Nguồn dữ liệu

- **Fruits-360** – H. Mureșan, M. Oltean (giấy phép MIT), https://github.com/fruits-360 – dùng để ghép tập dễ `dataset/de6`.
- **Fruit Images for Object Detection** – mbkinaci, Kaggle – ảnh thật nền trắng (táo, chuối, cam).
- **Fruit Detection** – Lakshay Tyagi, Kaggle (CC0) – ảnh phức tạp, huấn luyện YOLO.
- **Ultralytics YOLO11** – https://github.com/ultralytics/ultralytics
