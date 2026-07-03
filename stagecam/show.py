import time

import cv2 as cv

from .face_tracker import FaceTracker
from .id_tracker import FaceIDTracker
from .speaker_detector import SpeakerDetector
from .director import DirectorStateMachine
from .frame_transformer import FrameTransformer, pad_bbox_for_display
from .config_manager import ConfigManager

try:
    import pyvirtualcam
    HAS_VIRTUAL_CAM = True
except ImportError:
    HAS_VIRTUAL_CAM = False


def show(camera_index=0, width=640, height=480, flip=True, window_name="StageCam",
         sample_every=3, variance_threshold=0.0015, cooldown_seconds=0.8,
         enable_virtual_cam=False, fps=30, display_scale=1.6):

    cap = cv.VideoCapture(camera_index)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)

    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    face_tracker = FaceTracker()
    id_tracker = FaceIDTracker()
    speaker_detector = SpeakerDetector(sample_every=sample_every)
    director = DirectorStateMachine(variance_threshold=variance_threshold,
                                     cooldown_seconds=cooldown_seconds)
    transformer = FrameTransformer(width, height)

    frame_index = 0
    vcam = None

    if enable_virtual_cam:
        if HAS_VIRTUAL_CAM:
            try:
                vcam = pyvirtualcam.Camera(width=width, height=height, fps=fps)
                print(f"[VirtualCam] 虚拟摄像头设备启动成功: {vcam.device}")
            except Exception as e:
                print(f"[VirtualCam] 虚拟摄像头初始化失败: {e}。将降级为标准窗口显示。")
                vcam = None
        else:
            print("[VirtualCam] 未检测到 pyvirtualcam 依赖，无法启动虚拟摄像头输出。请运行 'pip install pyvirtualcam'。")

    if vcam is None:
        cv.namedWindow(window_name, cv.WINDOW_NORMAL)
        cv.resizeWindow(window_name, int(width * display_scale), int(height * display_scale))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if flip:
            frame = cv.flip(frame, 1)

        frame_h, frame_w = frame.shape[:2]

        raw_bboxes = face_tracker.detect(frame)
        tracked = id_tracker.update(raw_bboxes)
        variances = speaker_detector.update(frame, tracked, frame_index)
        chosen_ids = director.decide(variances, tracked.keys(), time.time())

        display_bboxes = [
            pad_bbox_for_display(tracked[fid], frame_w, frame_h,
                                 num_people=len(chosen_ids))
            for fid in chosen_ids if fid in tracked
        ]

        transformed = transformer.transform(frame, display_bboxes)

        if vcam is not None:
            rgb_frame = cv.cvtColor(transformed, cv.COLOR_BGR2RGB)
            vcam.send(rgb_frame)
            vcam.sleep_until_next_frame()
        else:
            cv.imshow(window_name, transformed)

        frame_index += 1
        if vcam is None:
            if cv.waitKey(1) & 0xFF == ord('q'):
                break
        else:
            if cv.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv.destroyAllWindows()
    if vcam is not None:
        vcam.close()
