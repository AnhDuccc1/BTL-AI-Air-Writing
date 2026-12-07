import os
import shutil
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RUNS_DIR = os.path.join(BASE_DIR, "runs")

# Tải mô hình phân loại YOLOv8 Nano siêu nhẹ
model = YOLO("yolov8n-cls.pt")

results = model.train(
    data=DATASET_DIR,
    epochs=40,
    imgsz=128,
    batch=32,
    project=RUNS_DIR,
    name="gtlh_cls",
    exist_ok=True,  # Ghi đè thư mục cũ để không bị xuất nhầm model từ lần train trước
    fliplr=0.0,     # Bắt buộc tắt lật ngang để không nhầm chữ G, L
    flipud=0.0,     # Bắt buộc tắt lật dọc để không nhầm chữ T
    degrees=12.0,   # Xoay nhẹ ±12 độ chống nghiêng tay
    scale=0.2
)

save_dir = str(results.save_dir)
best_pt = os.path.join(save_dir, "weights", "best.pt")
best_model = YOLO(best_pt)

# In ra thứ tự lớp thực tế YOLO đã học để đối chiếu với file run
print(f"\n[THU TU LOP] {best_model.names}")

best_model.export(format="onnx", imgsz=128, opset=12, simplify=True)

# Copy file best.onnx ra thẳng thư mục gốc để dễ sử dụng và chép sang Pi 4
src_onnx = os.path.join(save_dir, "weights", "best.onnx")
dst_onnx = os.path.join(BASE_DIR, "best.onnx")
shutil.copyfile(src_onnx, dst_onnx)

print(f"\n[THANH CONG] Da xuat va luu model tai: {dst_onnx}")