"""
后台人脸登录验证模块。

两种模式（在 config.json 的 face_login.mode 里配置）：
  - "any_face"：只要求镜头前出现一个真实的、能稳定追踪到 468 点网格的人脸，
                并检测到至少一次自然眨眼（防止用静态照片冒充）。
                不判断"是不是同一个人"，符合你"怕误拒，只要是真人脸就放行"的需求。
  - "identity"：在 any_face 的基础上，再比对人脸几何结构是否匹配
                enroll_face.py 注册过的档案，更接近"认脸"而不只是"认活人"。

注意：这套几何比对方案复用现有 mediapipe Face Mesh，不需要装任何新依赖，
但本质上是在比"脸型结构比例"，不是工业级人脸识别特征向量，
安全强度大致是"能挡住随手糊弄"的级别，不建议用在高安全要求的场景。
"""
import json
import os
import time

import numpy as np

# EAR（眼睛纵横比）用的关键点下标，基于 mediapipe FaceMesh 468点网格的标准取法
_RIGHT_EYE = (33, 160, 158, 133, 153, 144)
_LEFT_EYE = (362, 385, 387, 263, 373, 380)


def _eye_aspect_ratio(landmarks, eye_idx):
    pts = [(landmarks[i].x, landmarks[i].y) for i in eye_idx]
    p1, p2, p3, p4, p5, p6 = pts

    def dist(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    vertical = dist(p2, p6) + dist(p3, p5)
    horizontal = dist(p1, p4)
    if horizontal <= 1e-6:
        return 0.35  # 退化情况按"睁眼"处理，避免误判成持续闭眼
    return vertical / (2 * horizontal)


def mesh_to_vector(landmarks):
    """提取中心化+尺度归一化后的几何向量，用于和 enrolled 档案比对。"""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)
    center = pts.mean(axis=0)
    pts_c = pts - center
    scale = np.mean(np.linalg.norm(pts_c, axis=1))
    return (pts_c / (scale + 1e-6)).tolist()


class FaceLoginManager:
    EAR_CLOSED = 0.18   # 低于这个值认为眼睛是闭着的
    EAR_OPEN = 0.25      # 从闭眼恢复到高于这个值，才算完整一次眨眼

    def __init__(self, profile_path="face_profile.json", mode="any_face",
                 similarity_threshold=1.6, required_stable_samples=6):
        self.profile_path = profile_path
        self.mode = mode
        self.similarity_threshold = similarity_threshold
        self.required_stable_samples = required_stable_samples
        self.profile_vectors = self._load_profile()

        if self.mode == "identity" and not self.profile_vectors:
            print("[FaceLogin] 警告：mode 设为 identity，但未找到有效的人脸档案"
                  f"（{self.profile_path}）。请先运行 enroll_face.py 录入，"
                  "否则身份比对会永远失败。")

    def _load_profile(self):
        if not os.path.exists(self.profile_path):
            return []
        try:
            with open(self.profile_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [np.array(v, dtype=np.float64) for v in data.get("samples", [])]
        except Exception as e:
            print(f"[FaceLogin] 读取人脸档案失败：{e}")
            return []

    def _identity_match(self, landmarks):
        if not self.profile_vectors:
            return False
        vec = np.array(mesh_to_vector(landmarks))
        dists = [float(np.linalg.norm(vec - ref)) for ref in self.profile_vectors]
        return min(dists) < self.similarity_threshold

    def run_scan(self, get_state, scan_seconds=5.0, poll_interval=0.15):
        """
        get_state: 无参函数，每次调用返回 (landmarks_dict, face_count)，
                  数据来自正在运行的摄像头推理线程（不会重复打开摄像头）。
        返回: (success: bool, message: str)
        """
        deadline = time.time() + scan_seconds
        stable_face_samples = 0
        blink_detected = False
        eye_was_closed = False
        identity_ok_samples = 0

        while time.time() < deadline:
            landmarks_dict, face_count = get_state()

            # 要求镜头里正好只有一个人脸，避免多人同框时比对对象不明确
            if face_count != 1 or not landmarks_dict:
                stable_face_samples = 0
                time.sleep(poll_interval)
                continue

            landmarks = next(iter(landmarks_dict.values()))
            stable_face_samples += 1

            ear = (
                _eye_aspect_ratio(landmarks, _LEFT_EYE)
                + _eye_aspect_ratio(landmarks, _RIGHT_EYE)
            ) / 2.0

            if ear < self.EAR_CLOSED:
                eye_was_closed = True
            elif ear > self.EAR_OPEN and eye_was_closed:
                blink_detected = True
                eye_was_closed = False

            if self.mode == "identity" and self._identity_match(landmarks):
                identity_ok_samples += 1

            face_ready = stable_face_samples >= self.required_stable_samples
            liveness_ready = blink_detected

            if self.mode == "any_face":
                if face_ready and liveness_ready:
                    return True, "活体检测通过"
            else:  # identity
                if face_ready and liveness_ready and identity_ok_samples >= 3:
                    return True, "身份比对通过"

            time.sleep(poll_interval)

        # 超时仍未通过，给出具体原因方便用户判断该怎么调整姿势/重试
        if stable_face_samples < self.required_stable_samples:
            return False, "未检测到稳定人脸，请正对摄像头、确保光线充足"
        if not blink_detected:
            return False, "未检测到眨眼动作，请自然眨眼以完成活体验证"
        return False, "身份比对未通过，请确认是否为已注册的人脸"
