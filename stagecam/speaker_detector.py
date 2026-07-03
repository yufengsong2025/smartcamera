"""
Stage 2：发言人特征提取（ROI 裁剪 + 稀疏帧采样）
只对每个人脸的 ROI 裁剪小图单独跑 Face Mesh + MAR，不再对整帧画面做多人脸网格。
sample_every 控制稀疏采样，中间跳过的帧复用上一次的方差值。
"""
import math
from collections import deque

import cv2 as cv
import mediapipe as mp
import numpy as np

_LIP_TOP, _LIP_BOTTOM = 13, 14
_LIP_LEFT, _LIP_RIGHT = 78, 308

# 3D 人脸网格归一化比对的几何距离阈值
# 同一人脸（含<0.01噪声）归一化距离约 0.5~1.0，不同人脸约 3~8（真实mesh）或 >15（随机数据）
# 实际使用建议阈值 2.0，可据实测微调
_FACE_SIMILARITY_THRESHOLD = 2.0


def _expand_bbox(bbox, frame_w, frame_h, ratio=0.3):
    x, y, w, h = bbox
    pad_x = int(w * ratio)
    pad_y = int(h * ratio)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(frame_w, x + w + pad_x)
    y2 = min(frame_h, y + h + pad_y)
    return x1, y1, x2, y2


def _mar_from_landmarks(landmarks, crop_w, crop_h):
    def px(idx):
        lm = landmarks[idx]
        return lm.x * crop_w, lm.y * crop_h

    tx, ty = px(_LIP_TOP)
    bx, by = px(_LIP_BOTTOM)
    lx, ly = px(_LIP_LEFT)
    rx, ry = px(_LIP_RIGHT)

    lip_height = math.hypot(bx - tx, by - ty)
    lip_width = math.hypot(rx - lx, ry - ly)
    return lip_height / lip_width if lip_width > 0 else 0.0


def compute_face_similarity(landmarks_a, landmarks_b):
    """
    比较两组 468 点 3D 人脸网格的几何相似度。
    内部做中心化 + 尺度归一化后计算欧氏距离，结果越小越像同一人。

    参数:
        landmarks_a: mediapipe face_mesh 输出的 468 个 NormalizedLandmark 列表
        landmarks_b: 同上
    返回:
        float: 归一化几何距离。同一人脸约 0.15~1.0，不同人脸约 3~8
    用法:
        dist = compute_face_similarity(prev_landmarks, curr_landmarks)
        is_same_person = dist < 2.0  # 建议阈值，可据实测微调
    """
    pts_a = np.array([[lm.x, lm.y, lm.z] for lm in landmarks_a], dtype=np.float64)
    pts_b = np.array([[lm.x, lm.y, lm.z] for lm in landmarks_b], dtype=np.float64)

    center_a = pts_a.mean(axis=0)
    center_b = pts_b.mean(axis=0)
    pts_a_c = pts_a - center_a
    pts_b_c = pts_b - center_b

    scale_a = np.mean(np.linalg.norm(pts_a_c, axis=1))
    scale_b = np.mean(np.linalg.norm(pts_b_c, axis=1))
    pts_a_n = pts_a_c / (scale_a + 1e-6)
    pts_b_n = pts_b_c / (scale_b + 1e-6)

    return float(np.linalg.norm(pts_a_n - pts_b_n))


class SpeakerDetector:
    def __init__(self, history_length=12, sample_every=3, roi_padding=0.3,
                 min_detection_confidence=0.5, min_tracking_confidence=0.5,
                 min_history_for_variance=8, profile_ratio_threshold=0.55):
        self.history_length = history_length
        self.sample_every = max(1, sample_every)
        self.roi_padding = roi_padding
        self.min_history_for_variance = min(max(4, min_history_for_variance), self.history_length)
        self.profile_ratio_threshold = profile_ratio_threshold

        self._mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = self._mp_face_mesh.FaceMesh(
            max_num_faces=1,
            # 🌟 修正：开启 refine_landmarks。
            # mediapipe 官方说明这个选项专门用 Attention Mesh 模型精修"嘴唇和眼睛周围"
            # 的关键点坐标——而我们算 MAR 恰好就是用嘴唇关键点。关掉时这几个点的抖动
            # 明显更大，容易在没说话时也算出虚高的方差，导致误锁定。
            # 代价：会增加一点 CPU 开销，如果树莓派上帧率掉得明显，可以把下面
            # sample_every 调大一点（比如 3->4）来抵消。
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self._histories = {}
        self._last_variance = {}
        self._landmarks = {}

    def update(self, frame, tracked_faces, frame_index):
        stale_ids = set(self._histories) - set(tracked_faces)
        for tid in stale_ids:
            self._histories.pop(tid, None)
            self._last_variance.pop(tid, None)
            self._landmarks.pop(tid, None)

        should_sample = (frame_index % self.sample_every) == 0
        if not should_sample:
            return dict(self._last_variance)

        frame_h, frame_w = frame.shape[:2]

        for face_id, bbox in tracked_faces.items():
            x1, y1, x2, y2 = _expand_bbox(bbox, frame_w, frame_h, self.roi_padding)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]
            crop_h, crop_w = crop.shape[:2]
            if crop_h == 0 or crop_w == 0:
                continue

            rgb_crop = cv.cvtColor(crop, cv.COLOR_BGR2RGB)
            results = self._face_mesh.process(rgb_crop)
            if not results.multi_face_landmarks:
                continue

            landmarks = results.multi_face_landmarks[0].landmark
            self._landmarks[face_id] = landmarks
            mar = _mar_from_landmarks(landmarks, crop_w, crop_h)

            # 侧脸保护：当人脸框宽高比过低（侧脸）时，唇宽被透视压缩，
            # MAR 会异常偏高，此处按宽高比做线性限幅修正
            bw, bh = bbox[2], bbox[3]
            bbox_aspect = bw / bh if bh > 0 else 1.0
            if bbox_aspect < self.profile_ratio_threshold:
                mar *= bbox_aspect / self.profile_ratio_threshold

            history = self._histories.setdefault(face_id, deque(maxlen=self.history_length))
            history.append(mar)

            # 冷启动优化：队列长度 >= min_history_for_variance 即开始计算方差，
            # 无需等到攒满 history_length 帧，缩短新 ID 的发言检测延迟
            if len(history) >= self.min_history_for_variance:
                self._last_variance[face_id] = float(np.var(history))

        return dict(self._last_variance)

    def get_landmarks(self, face_id=None):
        """返回指定 face_id 的最新 468 点 3D 网格，不传则返回全部 {face_id: landmarks}。"""
        if face_id is not None:
            return self._landmarks.get(face_id)
        return dict(self._landmarks)

    def reset(self):
        self._histories.clear()
        self._last_variance.clear()
        self._landmarks.clear()
