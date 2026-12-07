import os
import time
import random
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils_canvas import get_dist, draw_hand_skeleton, draw_aim_progress, normalize_canvas

# --- CẤU HÌNH ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

CLASSES = ["G", "H", "L", "T", "UNKNOWN"]
KEY_TO_CLASS = {
    "G": "G",
    "H": "H",
    "L": "L",
    "T": "T",
    "U": "UNKNOWN",  # Bấm phím U để lưu chữ C, O, nét lỗi vào thư mục UNKNOWN
}

STABILIZE_TIME = 0.5        # Chỉ chờ 0.5s ở nét đầu tiên của mỗi chữ
MAX_LOST_FRAMES = 8         # Giữ tọa độ tới 8 khung hình nếu tay vẩy nhanh bị nhòe
TWO_FINGER_CONFIRM = 4      # Phải giơ 2 ngón liên tục 4 khung hình mới ngắt nét (chống đứt nét cong)

for split in ["train", "val"]:
    for cls_name in CLASSES:
        os.makedirs(os.path.join(DATASET_DIR, split, cls_name), exist_ok=True)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.45,
    min_hand_presence_confidence=0.45,
    min_tracking_confidence=0.45
)
detector = vision.HandLandmarker.create_from_options(options)

def count_samples(cls_name):
    tr = len(os.listdir(os.path.join(DATASET_DIR, "train", cls_name)))
    va = len(os.listdir(os.path.join(DATASET_DIR, "val", cls_name)))
    return tr + va

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
ret, test_frame = cap.read()
h, w, _ = test_frame.shape

def reset_state():
    return np.zeros((h, w), dtype=np.uint8), 0, 0, None, False

canvas, prev_x, prev_y, aim_start_time, first_stroke_done = reset_state()
lost_frames = 0
two_finger_frames = 0
last_ts = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    # Nút XOA nhanh bằng tay
    cv2.rectangle(frame, (15, 10), (105, 48), (50, 50, 50), -1)
    cv2.rectangle(frame, (15, 10), (105, 48), (200, 200, 200), 1)
    cv2.putText(frame, "XOA", (35, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Dùng timestamp thời gian thực (ms) để MediaPipe bám chuyển động cong chính xác
    now_ts = int(time.time() * 1000)
    if now_ts <= last_ts:
        now_ts = last_ts + 1
    last_ts = now_ts

    result = detector.detect_for_video(mp_image, now_ts)

    is_drawing_pose = False
    state_label = "CHO TAY"

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        draw_hand_skeleton(frame, lm, w, h)
        wrist = lm[0]

        # Nới ngưỡng ngón trỏ (1.08) và siết ngưỡng ngón giữa (1.28) để không đứt nét khi xoay cổ tay
        index_up = get_dist(wrist, lm[8], w, h) > get_dist(wrist, lm[6], w, h) * 1.08
        middle_up = get_dist(wrist, lm[12], w, h) > get_dist(wrist, lm[10], w, h) * 1.28

        raw_x, raw_y = int(lm[8].x * w), int(lm[8].y * h)

        # TRƯỜNG HỢP 1: Giơ 2 ngón (Trỏ + Giữa) -> Phải giữ đủ 4 frame mới ngắt nét
        if index_up and middle_up:
            two_finger_frames += 1
            cv2.circle(frame, (raw_x, raw_y), 10, (255, 255, 255), 2)

            if two_finger_frames >= TWO_FINGER_CONFIRM:
                state_label = "NHAC BUT"
                prev_x, prev_y = 0, 0
                aim_start_time = None
                lost_frames = MAX_LOST_FRAMES + 1
                if 15 <= raw_x <= 105 and 10 <= raw_y <= 48:
                    canvas, prev_x, prev_y, aim_start_time, first_stroke_done = reset_state()

        # TRƯỜNG HỢP 2: Chỉ giơ ngón trỏ -> Vẽ liền mạch
        elif index_up and not middle_up:
            two_finger_frames = 0
            is_drawing_pose = True
            lost_frames = 0

            if not first_stroke_done:
                state_label = "CAN CHINH 0.5s"
                if aim_start_time is None:
                    aim_start_time = time.time()
                elapsed = time.time() - aim_start_time

                if elapsed < STABILIZE_TIME:
                    draw_aim_progress(frame, (raw_x, raw_y), elapsed / STABILIZE_TIME)
                    prev_x, prev_y = 0, 0
                else:
                    first_stroke_done = True

            if first_stroke_done:
                state_label = "DANG VE"
                if prev_x == 0 and prev_y == 0:
                    sx, sy = raw_x, raw_y
                else:
                    sx = int(0.65 * raw_x + 0.35 * prev_x)
                    sy = int(0.65 * raw_y + 0.35 * prev_y)

                cv2.circle(frame, (sx, sy), 7, (0, 255, 0), -1)
                if prev_x != 0 and prev_y != 0:
                    cv2.line(canvas, (prev_x, prev_y), (sx, sy), 255, 10)
                prev_x, prev_y = sx, sy
        else:
            two_finger_frames = 0

    if not is_drawing_pose:
        lost_frames += 1
        if lost_frames > MAX_LOST_FRAMES:
            prev_x, prev_y = 0, 0
            aim_start_time = None

    frame[canvas > 0] = (0, 255, 0)

    # Ô xem trước ảnh 128x128 ở góc phải
    norm_preview = normalize_canvas(canvas)
    if norm_preview is not None:
        preview_bgr = cv2.cvtColor(norm_preview, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(preview_bgr, (0, 0), (127, 127), (0, 255, 255), 2)
        frame[10:138, w-138:w-10] = preview_bgr

    # Hiển thị trạng thái bút và số mẫu đã thu thập
    cv2.putText(frame, f"Trang thai: {state_label}", (120, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    for idx, cls_name in enumerate(CLASSES):
        text = f"{cls_name}: {count_samples(cls_name)}"
        cv2.putText(frame, text, (15, 80 + idx * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    cv2.putText(frame, "Bam G/T/L/H/U(UNKNOWN): Luu | 'c': Xoa | 'q': Thoat", (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Buoc 1: Thu thap mau G, H, L, T, UNKNOWN", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas, prev_x, prev_y, aim_start_time, first_stroke_done = reset_state()
    elif key != 255:
        char_pressed = chr(key).upper()
        if char_pressed in KEY_TO_CLASS and norm_preview is not None:
            target_cls = KEY_TO_CLASS[char_pressed]
            split = "val" if random.random() < 0.2 else "train"
            save_dir = os.path.join(DATASET_DIR, split, target_cls)
            file_idx = len(os.listdir(save_dir)) + 1
            while os.path.exists(os.path.join(save_dir, f"{target_cls}_{file_idx:04d}.png")):
                file_idx += 1
            filename = f"{target_cls}_{file_idx:04d}.png"
            cv2.imwrite(os.path.join(save_dir, filename), norm_preview)
            print(f"Da luu -> {split}/{target_cls}/{filename}")
            canvas, prev_x, prev_y, aim_start_time, first_stroke_done = reset_state()

detector.close()
cap.release()
cv2.destroyAllWindows()