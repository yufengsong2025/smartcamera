"""
Stage 1：轻量级人脸检测
用 mediapipe FaceDetection（短距离模型）快速定位人脸矩形框，
每帧都跑，给后续的身份追踪/发言人判定提供稳定输入。
"""
import cv2 as cv
import mediapipe as mp


class FaceTracker:
    def __init__(self, min_detection_confidence=0.6):
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_detection_confidence
        )

    def detect(self, frame):
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb)
        bboxes = []

        if results.detections:
            ih, iw, _ = frame.shape
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                x = int(bboxC.xmin * iw)
                y = int(bboxC.ymin * ih)
                w = int(bboxC.width * iw)
                h = int(bboxC.height * ih)
                x = max(0, x)
                y = max(0, y)
                w = max(1, min(w, iw - x))
                h = max(1, min(h, ih - y))
                bboxes.append((x, y, w, h))

        return bboxes
