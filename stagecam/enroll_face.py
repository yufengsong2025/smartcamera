"""
人脸档案录入脚本 —— 只能在树莓派终端/SSH 里手动运行，不对外暴露任何网页接口。

这是刻意设计成这样的：如果把"注册新管理员人脸"做成一个网页按钮，
那任何能打开网页的人都能把自己的脸注册成"管理员"，人脸登录就形同虚设了。
所以注册这一步必须要有本机/SSH 操作权限才能做。

用法：
    1. 先停止 main.py（人脸登录用的摄像头和这里用的是同一个物理摄像头，
       不能被两个进程同时打开）。
    2. 在树莓派终端运行：
           python enroll_face.py
    3. 正对摄像头，保持自然表情，按提示等待采集完成（默认采 30 个样本）。
    4. 采集完会在当前目录生成/覆盖 face_profile.json。
    5. 把 config.json 里加上（或修改）：
           "face_login": { "mode": "identity" }
       重新启动 main.py 即可启用身份比对登录。

如果你是通过没有图形界面的纯 SSH 连接树莓派（看不到 cv.imshow 弹出的窗口），
把下面带 "cv.imshow" / "cv.waitKey" 的两行删掉就行，看终端打印的采集进度即可，
不影响功能。
"""
import json
import time

import cv2 as cv
import mediapipe as mp
import numpy as np

CAMERA_INDEX = 0
SAMPLES_NEEDED = 30
OUTPUT_PATH = "face_profile.json"


def _mesh_to_vector(landmarks):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)
    center = pts.mean(axis=0)
    pts_c = pts - center
    scale = np.mean(np.linalg.norm(pts_c, axis=1))
    return (pts_c / (scale + 1e-6)).tolist()


def main():
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.6, min_tracking_confidence=0.6,
    )

    cap = cv.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("无法打开摄像头，请确认 main.py 已经停止运行（同一个摄像头不能被两个程序同时占用）。")
        return

    print(f"准备录入人脸档案，请正对摄像头，保持自然表情。需要采集 {SAMPLES_NEEDED} 个有效样本……")

    samples = []
    while len(samples) < SAMPLES_NEEDED:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv.flip(frame, 1)
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            samples.append(_mesh_to_vector(landmarks))
            print(f"已采集 {len(samples)}/{SAMPLES_NEEDED}")
        else:
            print("未检测到人脸，请正对摄像头……")

        cv.imshow("人脸录入 - 按 q 取消", frame)
        if cv.waitKey(1) & 0xFF == ord('q'):
            print("已取消录入。")
            cap.release()
            cv.destroyAllWindows()
            return

        time.sleep(0.1)

    cap.release()
    cv.destroyAllWindows()

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"samples": samples}, f)

    print(f"录入完成！已保存到 {OUTPUT_PATH}。")
    print('接下来把 config.json 里 face_login.mode 改成 "identity"，重启 main.py 即可启用身份比对登录。')


if __name__ == "__main__":
    main()
