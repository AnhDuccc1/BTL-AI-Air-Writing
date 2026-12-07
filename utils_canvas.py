import cv2
import numpy as np

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

def get_dist(lm1, lm2, w, h):
    return np.hypot((lm2.x - lm1.x) * w, (lm2.y - lm1.y) * h)

def draw_hand_skeleton(img, landmarks, w, h):
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(img, points[start_idx], points[end_idx], (160, 160, 160), 1)

def draw_aim_progress(img, center, progress):
    """Vẽ vòng tròn màu vàng nạp dần từ 0.0 -> 1.0 trong 0.5s ổn định"""
    cv2.circle(img, center, 16, (0, 200, 255), 1)
    end_angle = int(360 * min(1.0, max(0.0, progress)))
    cv2.ellipse(img, center, (16, 16), -90, 0, end_angle, (0, 255, 255), 3)

def normalize_canvas(gray_canvas, target_size=128, pad=16):
    """Cắt sát vùng nét vẽ, giữ nguyên tỷ lệ và căn giữa vào khung đen 128x128"""
    coords = cv2.findNonZero(gray_canvas)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    if w < 15 and h < 15:
        return None

    cropped = gray_canvas[y:y+h, x:x+w]
    inner_size = target_size - 2 * pad
    scale = inner_size / max(w, h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    _, resized = cv2.threshold(resized, 50, 255, cv2.THRESH_BINARY)

    normalized = np.zeros((target_size, target_size), dtype=np.uint8)
    ox = (target_size - new_w) // 2
    oy = (target_size - new_h) // 2
    normalized[oy:oy+new_h, ox:ox+new_w] = resized
    return normalized