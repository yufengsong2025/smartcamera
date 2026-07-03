import time

import cv2 as cv


def pad_bbox_for_display(bbox, frame_w, frame_h, num_people=2):
    """在人脸框基础上外扩，使裁剪结果包含头肩区域（仅用于最终显示）。
    num_people: 当前画面中的人数，单人紧凑、双人适中、三人及以上宽松。"""
    x, y, w, h = bbox
    if num_people == 1:
        pad_x = int(w * 0.12)
        pad_top = int(h * 0.25)
        pad_bottom = int(h * 0.10)
    elif num_people == 2:
        pad_x = int(w * 0.15)
        pad_top = int(h * 0.30)
        pad_bottom = int(h * 0.15)
    else:
        pad_x = int(w * 0.35)
        pad_top = int(h * 0.50)
        pad_bottom = int(h * 0.20)

    xmin = max(0, x - pad_x)
    xmax = min(frame_w, x + w + pad_x)
    ymin = max(0, y - pad_top)
    ymax = min(frame_h, y + h + pad_bottom)

    return xmin, ymin, xmax - xmin, ymax - ymin


class FrameTransformer:
    def __init__(self, frame_width, frame_height):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.prev_cx = frame_width // 2
        self.prev_cy = frame_height // 2
        self.zoom_factor = 1.0
        self.target_zoom = 1.0
        self.start_time = time.time()
        self.smooth_speed = 0.15
        self.zoom_smooth_speed = 0.12

    def get_target_center_and_zoom(self, bboxes):
        if not bboxes:
            return self.prev_cx, self.prev_cy, 1.0

        x_min = min([x for x, y, w, h in bboxes])
        y_min = min([y for x, y, w, h in bboxes])
        x_max = max([x + w for x, y, w, h in bboxes])
        y_max = max([y + h for x, y, w, h in bboxes])

        face_w = x_max - x_min
        face_h = y_max - y_min

        # 自适应填充比与缩放上限：单人 58%，双人 72%，三人及以上 55%
        if len(bboxes) == 1:
            TARGET_FILL = 0.58
            MAX_ZOOM = 4.0
        elif len(bboxes) == 2:
            TARGET_FILL = 0.72
            MAX_ZOOM = 3.0
        else:
            TARGET_FILL = 0.55
            MAX_ZOOM = 2.0

        zoom_w = self.frame_width / (face_w + 1e-6) * TARGET_FILL
        zoom_h = self.frame_height / (face_h + 1e-6) * TARGET_FILL
        self.target_zoom = min(zoom_w, zoom_h)
        self.target_zoom = max(1.0, min(self.target_zoom, MAX_ZOOM))

        cx = int((x_min + x_max) / 2)
        cy = int((y_min + y_max) / 2)

        return cx, cy, self.target_zoom

    def smooth_transition(self, current, target):
        return int(current + (target - current) * self.smooth_speed)

    def transform(self, frame, bboxes):
        elapsed = time.time() - self.start_time
        if elapsed < 1.5:
            return frame

        cx, cy, target_zoom = self.get_target_center_and_zoom(bboxes)

        self.prev_cx = self.smooth_transition(self.prev_cx, cx)
        self.prev_cy = self.smooth_transition(self.prev_cy, cy)
        self.zoom_factor += (target_zoom - self.zoom_factor) * self.zoom_smooth_speed

        zoom_w = int(self.frame_width / self.zoom_factor)
        zoom_h = int(self.frame_height / self.zoom_factor)

        # 限制中心点，确保裁剪窗口不超出画面（消除黑边）
        half_w = zoom_w // 2
        half_h = zoom_h // 2
        cx_clamped = max(half_w, min(self.frame_width - half_w, self.prev_cx))
        cy_clamped = max(half_h, min(self.frame_height - half_h, self.prev_cy))

        x1 = cx_clamped - half_w
        y1 = cy_clamped - half_h
        x2 = x1 + zoom_w
        y2 = y1 + zoom_h

        cropped = frame[y1:y2, x1:x2]
        resized = cv.resize(cropped, (self.frame_width, self.frame_height))
        return resized
