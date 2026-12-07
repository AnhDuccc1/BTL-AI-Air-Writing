import os
import time
import cv2
import numpy as np
import onnxruntime as ort
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils_canvas import get_dist, draw_hand_skeleton, draw_aim_progress, normalize_canvas

# --- CẤU HÌNH ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
ONNX_MODEL_PATH = os.path.join(BASE_DIR, "best.onnx")

CLASSES = ["G", "H", "L", "T", "UNKNOWN"]  # Phải xếp đúng thứ tự bảng chữ cái A-Z
STABILIZE_TIME = 0.5            # Giữ 0.5s để ổn định đầu ngón trước khi vẽ
AUTO_SUBMIT_DELAY = 1.8         # Ngừng vẽ 1.8s sẽ tự động chốt chữ (đủ thời gian chuyển nét T, H)
MAX_LOST_FRAMES = 5

# Bảng quy đổi mã Hex gửi qua SPI xuống STM32 Bluepill
SPI_COMMANDS = {
    "G": [0x8C, 0x4E],
    "T": [0xC3, 0x33],
    "L": [0x4C, 0xCE],
    "H": [0x36, 0x73],
}

# --- KHỞI TẠO GIAO TIẾP SPI (Raspberry Pi 4) ---
spi = None
try:
    import spidev
    spi = spidev.SpiDev()
    spi.open(0, 0)              # SPI0, CE0 (Pin 24)
    spi.max_speed_hz = 500000   # 500 kHz ổn định với STM32
    spi.mode = 0
    print("[SPI] Da ket noi SPI0 CE0 tren Raspberry Pi!")
except Exception:
    print("[SPI] Dang chay che do mo phong tren PC (chua co phan cung spidev).")

def send_spi_bytes(byte_list):
    hex_str = " ".join([f"0x{b:02X}" for b in byte_list])
    if spi is not None:
        spi.xfer2(list(byte_list))
        print(f"[SPI SENT] Da gui qua MOSI: [{hex_str}]")
    else:
        print(f"[SPI SIM] Gia lap gui: [{hex_str}]")

# --- KHỞI TẠO MÔ HÌNH PHÂN LOẠI ONNX ---
session = ort.InferenceSession(ONNX_MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

def predict_symbol(norm_img):
    img_rgb = cv2.cvtColor(norm_img, cv2.COLOR_GRAY2RGB)
    blob = img_rgb.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))
    blob = np.expand_dims(blob, axis=0)

    outputs = session.run(None, {input_name: blob})[0][0]
    pred_idx = int(np.argmax(outputs))
    confidence = float(outputs[pred_idx])
    return CLASSES[pred_idx], confidence

# --- KHỞI TẠO MEDIAPIPE ---
base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
ret, test_frame = cap.read()
h, w, _ = test_frame.shape

canvas = np.zeros((h, w), dtype=np.uint8)
prev_x, prev_y = 0, 0
lost_frames = 0
aim_start_time = None
last_ts = 0

has_drawn = False
last_active_time = 0.0
status_text = "Giu 1 ngon 0.5s de ve G, T, L, H..."

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    # Nút XOA nhanh bằng tay
    cv2.rectangle(frame, (15, 10), (105, 48), (50, 50, 50), -1)
    cv2.putText(frame, "XOA", (35, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    now_ts = int(time.time() * 1000)
    if now_ts <= last_ts:
        now_ts = last_ts + 1
    last_ts = now_ts

    result = detector.detect_for_video(mp_image, now_ts)

    is_one_finger = False
    trigger_predict = False

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        draw_hand_skeleton(frame, lm, w, h)
        wrist = lm[0]

        index_up = get_dist(wrist, lm[8], w, h) > get_dist(wrist, lm[6], w, h) * 1.15
        middle_up = get_dist(wrist, lm[12], w, h) > get_dist(wrist, lm[10], w, h) * 1.20
        ring_up = get_dist(wrist, lm[16], w, h) > get_dist(wrist, lm[14], w, h) * 1.15
        pinky_up = get_dist(wrist, lm[20], w, h) > get_dist(wrist, lm[18], w, h) * 1.15
        fingers_count = sum([index_up, middle_up, ring_up, pinky_up])

        raw_x, raw_y = int(lm[8].x * w), int(lm[8].y * h)

        # TRẠNG THÁI 1: Xòe bàn tay (>= 4 ngón) -> Chốt chữ và gửi SPI ngay lập tức
        if fingers_count >= 4:
            prev_x, prev_y = 0, 0
            aim_start_time = None
            lost_frames = MAX_LOST_FRAMES + 1
            if has_drawn:
                trigger_predict = True

        # TRẠNG THÁI 2: Giơ 2 ngón (Trỏ + Giữa) -> Nhấc bút chuyển nét (viết T, H) hoặc Xóa
        elif index_up and middle_up and fingers_count == 2:
            cv2.circle(frame, (raw_x, raw_y), 10, (255, 255, 255), 2)
            prev_x, prev_y = 0, 0
            aim_start_time = None
            lost_frames = MAX_LOST_FRAMES + 1
            if 15 <= raw_x <= 105 and 10 <= raw_y <= 48:
                canvas = np.zeros((h, w), dtype=np.uint8)
                has_drawn = False
                status_text = "Da xoa bang!"

        # TRẠNG THÁI 3: Giơ 1 ngón trỏ -> Đợi ổn định 0.5s rồi mới VẼ
        elif index_up and fingers_count == 1:
            is_one_finger = True
            lost_frames = 0
            last_active_time = time.time()

            if aim_start_time is None:
                aim_start_time = time.time()

            elapsed = time.time() - aim_start_time

            if elapsed < STABILIZE_TIME:
                # Đang căn chỉnh 0.5s -> Vòng vàng nạp dần, chưa ra mực
                draw_aim_progress(frame, (raw_x, raw_y), elapsed / STABILIZE_TIME)
                prev_x, prev_y = 0, 0
            else:
                # Đã qua 0.5s -> Bắt đầu vẽ nét xanh
                has_drawn = True
                if prev_x == 0 and prev_y == 0:
                    sx, sy = raw_x, raw_y
                else:
                    sx = int(0.65 * raw_x + 0.35 * prev_x)
                    sy = int(0.65 * raw_y + 0.35 * prev_y)

                cv2.circle(frame, (sx, sy), 7, (0, 255, 0), -1)
                if prev_x != 0 and prev_y != 0:
                    cv2.line(canvas, (prev_x, prev_y), (sx, sy), 255, 10)
                prev_x, prev_y = sx, sy

    if not is_one_finger:
        lost_frames += 1
        if lost_frames > MAX_LOST_FRAMES:
            prev_x, prev_y = 0, 0
            aim_start_time = None

        # Nếu đã có nét vẽ và ngừng thao tác quá 1.8 giây -> Tự động chốt chữ
        if has_drawn and (time.time() - last_active_time > AUTO_SUBMIT_DELAY):
            trigger_predict = True

    if trigger_predict:
        norm_img = normalize_canvas(canvas)
        if norm_img is not None:
            label, conf = predict_symbol(norm_img)
            if label == "UNKNOWN":
                status_text = f"Ky tu la / Khong hop le ({conf*100:.0f}%) - Bo qua!"
            elif conf >= 0.80:
                spi_bytes = SPI_COMMANDS[label]
                send_spi_bytes(spi_bytes)
                hex_str = " ".join([f"0x{b:02X}" for b in spi_bytes])
                status_text = f"Ky tu: {label} ({conf*100:.0f}%) -> SPI [{hex_str}]"
            else:
                status_text = f"Chua ro ({label} {conf*100:.0f}%) - Thu lai!"

        canvas = np.zeros((h, w), dtype=np.uint8)
        prev_x, prev_y = 0, 0
        aim_start_time = None
        has_drawn = False

    frame[canvas > 0] = (0, 255, 0)
    cv2.putText(frame, status_text, (120, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    cv2.imshow("Air Writing G-T-L-H (0.5s Stabilized)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

if spi is not None:
    spi.close()
detector.close()
cap.release()
cv2.destroyAllWindows()