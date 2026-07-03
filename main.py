import os
import time
import secrets
import threading
import requests

import cv2
import numpy as np
from flask import (
    Flask, render_template, Response, jsonify, session, redirect, request,
)
from stagecam import (
    FaceTracker,
    FaceIDTracker,
    SpeakerDetector,
    DirectorStateMachine,
    FrameTransformer,
    pad_bbox_for_display,
    ConfigManager,
    FaceLoginManager,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
if not os.path.isdir(TEMPLATE_DIR):
    TEMPLATE_DIR = BASE_DIR
app = Flask(__name__, template_folder=TEMPLATE_DIR)

app.secret_key = secrets.token_hex(16)

config = ConfigManager.load_config("config.json")
CAM_INDEX = ConfigManager.get("camera", "camera_index", 0)
CAM_WIDTH = ConfigManager.get("camera", "width", 640)
CAM_HEIGHT = ConfigManager.get("camera", "height", 480)
CAM_FLIP = ConfigManager.get("camera", "flip", True)

SAMPLE_EVERY = ConfigManager.get("algorithm", "sample_every", 3)
VAR_THRESHOLD = ConfigManager.get("algorithm", "variance_threshold", 0.0015)
COOLDOWN_SEC = ConfigManager.get("algorithm", "cooldown_seconds", 1.8)
HOLD_SEC = ConfigManager.get("algorithm", "hold_seconds", 1.0)
ROI_PADDING = ConfigManager.get("algorithm", "roi_padding", 0.3)

LOOP_TARGET_FPS = ConfigManager.get("algorithm", "loop_target_fps", 20)
JPEG_QUALITY = ConfigManager.get("algorithm", "jpeg_quality", 75)

FACE_LOGIN_MODE = ConfigManager.get("face_login", "mode", "any_face")
FACE_LOGIN_SIMILARITY_THRESHOLD = ConfigManager.get("face_login", "similarity_threshold", 1.6)
FACE_LOGIN_SCAN_SECONDS = ConfigManager.get("face_login", "scan_seconds", 5.0)
ADMIN_SESSION_TIMEOUT = ConfigManager.get("face_login", "session_timeout_seconds", 1800)

GUEST_PASSWORD = str(ConfigManager.get("guest_login", "password", "123"))
GUEST_SESSION_TIMEOUT = ConfigManager.get("guest_login", "session_timeout_seconds", 7200)

# 预监特写人脸占比缩放因子：1.5 倍宽高 → 人脸宽度约占画面 66.7%
PVW_FACE_SCALE = 1.7

face_login_manager = FaceLoginManager(
    profile_path="face_profile.json",
    mode=FACE_LOGIN_MODE,
    similarity_threshold=FACE_LOGIN_SIMILARITY_THRESHOLD,
)


def is_admin_authenticated():
    ts = session.get('admin_authenticated_at')
    return ts is not None and (time.time() - ts) < ADMIN_SESSION_TIMEOUT


def is_guest_authenticated():
    if is_admin_authenticated():
        return True
    ts = session.get('guest_authenticated_at')
    return ts is not None and (time.time() - ts) < GUEST_SESSION_TIMEOUT


class CameraBroadcaster:
    def __init__(self):
        self.latest_frame = None
        self.latest_raw_frame = None
        self.latest_landmarks = {}
        self.latest_face_count = 0
        self.lock = threading.Lock()
        self.running = False
        self.cap = None
        self.live = False
        self._standby_cache = {}
        # 预监机位相关
        self.pvw_frames = {}           # fid -> jpeg bytes
        self.slot_fids = [None, None, None]
        self._pvw_standby_cache = {}
        self.manual_lock_fid = None
        self.wide_mode = False  # 新增：强制全景模式

    def is_live(self):
        return self.live

    def set_live(self, value: bool):
        self.live = bool(value)

    def get_face_state(self):
        with self.lock:
            return dict(self.latest_landmarks), self.latest_face_count

    def get_standby_jpeg(self, text):
        if text in self._standby_cache:
            return self._standby_cache[text]
        h, w = int(CAM_HEIGHT), int(CAM_WIDTH)
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (22, 18, 16)
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = max(0.6, w / 640.0)
        thick = 2
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        x = max(0, (w - tw) // 2)
        y = (h + th) // 2
        cv2.putText(img, text, (x, y), font, scale, (120, 115, 130), thick, cv2.LINE_AA)
        ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        data = buf.tobytes() if ok else b''
        self._standby_cache[text] = data
        return data

    def get_pvw_standby_jpeg(self, text):
        w, h = 320, 240
        if text in self._pvw_standby_cache:
            return self._pvw_standby_cache[text]
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (22, 18, 16)
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = 0.6
        thick = 1
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        x = max(0, (w - tw) // 2)
        y = (h + th) // 2
        cv2.putText(img, text, (x, y), font, scale, (120, 115, 130), thick, cv2.LINE_AA)
        ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        data = buf.tobytes() if ok else b''
        self._pvw_standby_cache[text] = data
        return data

    def start(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(CAM_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        self.running = True
        threading.Thread(target=self._run_inference, daemon=True).start()
    
    def lock_face(self, slot):
        """手动锁定指定机位的 fid"""
        with self.lock:
            if 0 <= slot < 3:
                fid = self.slot_fids[slot]
                if fid is not None and fid in self.pvw_frames:
                    self.manual_lock_fid = fid
                    return True
        return False

    def unlock_face(self):
        """解除手动锁定"""
        with self.lock:
            self.manual_lock_fid = None

    def _run_inference(self):
        face_tracker = FaceTracker(min_detection_confidence=0.5)
        id_tracker = FaceIDTracker()
        speaker_detector = SpeakerDetector(sample_every=SAMPLE_EVERY, roi_padding=ROI_PADDING)
        director = DirectorStateMachine(variance_threshold=VAR_THRESHOLD, cooldown_seconds=COOLDOWN_SEC,
                                        hold_seconds=HOLD_SEC)

        frame = None
        for _ in range(60):
            ok, f = self.cap.read()
            if ok and f is not None:
                frame = f
                break
            time.sleep(0.1)
        if frame is None:
            print("[Fatal Error] 无法从摄像头读取画面！"
                  "请检查 config.json 的 camera_index、排线/USB 连接，"
                  "以及摄像头是否被其他程序（如 enroll_face.py）占用。")
            return
        frame_h, frame_w = frame.shape[:2]
        transformer = FrameTransformer(frame_w, frame_h)

        frame_index = 0
        target_interval = 1.0 / max(1, LOOP_TARGET_FPS)

        while self.running and self.cap.isOpened():
            loop_start = time.time()

            ret, frame = self.cap.read()
            if not ret:
                break

            if CAM_FLIP:
                frame = cv2.flip(frame, 1)

            # 原始帧（登录预览用）
            ok_raw, raw_buf = cv2.imencode(
                '.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            if ok_raw:
                with self.lock:
                    self.latest_raw_frame = raw_buf.tobytes()

            raw_bboxes = face_tracker.detect(frame)
            tracked = id_tracker.update(raw_bboxes)
            variances = speaker_detector.update(frame, tracked, frame_index)
            # 手动锁定逻辑优先，否则交给导演决策
            if self.manual_lock_fid is not None and self.manual_lock_fid in tracked:
                chosen_ids = [self.manual_lock_fid]
            else:
                if self.wide_mode:
                    chosen_ids = list(tracked.keys())          # 全景：显示所有人脸
                elif self.manual_lock_fid is not None and self.manual_lock_fid in tracked:
                    chosen_ids = [self.manual_lock_fid]        # 手动锁定某人
                else:
                    chosen_ids = director.decide(variances, tracked.keys(), time.time())  # AI 自动决策

            display_bboxes = [
                pad_bbox_for_display(tracked[fid], frame_w, frame_h, num_people=len(chosen_ids))
                for fid in chosen_ids if fid in tracked
            ]
            staged_frame = transformer.transform(frame.copy(), display_bboxes)

            ret, buffer = cv2.imencode(
                '.jpg', staged_frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            if ret:
                with self.lock:
                    self.latest_frame = buffer.tobytes()
                    self.latest_landmarks = speaker_detector.get_landmarks()
                    self.latest_face_count = len(tracked)

            # ========== 预监机位特写帧生成（扩大裁剪区域） ==========
            all_fids = list(tracked.keys())
            for i in range(3):
                if self.slot_fids[i] is not None and self.slot_fids[i] not in tracked:
                    self.slot_fids[i] = None
            unassigned = [fid for fid in all_fids if fid not in self.slot_fids]
            unassigned.sort()
            slot_idx = 0
            for fid in unassigned:
                while slot_idx < 3 and self.slot_fids[slot_idx] is not None:
                    slot_idx += 1
                if slot_idx >= 3:
                    break
                self.slot_fids[slot_idx] = fid
                slot_idx += 1

            pvw_w, pvw_h = 320, 240
            new_pvw = {}
            for i in range(3):
                fid = self.slot_fids[i]
                if fid is not None and fid in tracked:
                    x, y, w, h = tracked[fid]
                    # 扩大裁剪区域，使人脸占比约 66%
                    cx = x + w / 2.0
                    cy = y + h / 2.0
                    crop_w = w * PVW_FACE_SCALE
                    crop_h = h * PVW_FACE_SCALE
                    x1 = max(0, int(cx - crop_w / 2))
                    y1 = max(0, int(cy - crop_h / 2))
                    x2 = min(frame_w, int(cx + crop_w / 2))
                    y2 = min(frame_h, int(cy + crop_h / 2))
                    if x2 > x1 and y2 > y1:
                        face_roi = frame[y1:y2, x1:x2]
                        resized = cv2.resize(face_roi, (pvw_w, pvw_h))
                        ok, buf = cv2.imencode('.jpg', resized, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                        if ok:
                            new_pvw[fid] = buf.tobytes()
            with self.lock:
                self.pvw_frames = new_pvw
            # ========== 预监特写结束 ==========

            frame_index += 1
            elapsed = time.time() - loop_start
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)


broadcaster = CameraBroadcaster()

# 跨设备共享数据（替代 localStorage）
shared_data = {
    "danmaku_total": 0,
    "latest_msg": None,
    "latest_gift": None,
    "debate_topic": "",
    "debate_pro": "",
    "debate_con": "",
    "votes_pro": 0,
    "votes_con": 0,
}
data_lock = threading.Lock()

def generate_frames(authed=False):
    while True:
        if not authed:
            chunk = broadcaster.get_standby_jpeg("PLEASE  LOG  IN")
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + chunk + b'\r\n')
            time.sleep(0.5)
            continue

        if not broadcaster.is_live():
            chunk = broadcaster.get_standby_jpeg("STAND  BY  -  OFFLINE")
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + chunk + b'\r\n')
            time.sleep(0.5)
            continue

        if broadcaster.latest_frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + broadcaster.latest_frame + b'\r\n')
        time.sleep(0.04)


def generate_raw_frames():
    while True:
        if broadcaster.latest_raw_frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + broadcaster.latest_raw_frame + b'\r\n')
        time.sleep(0.05)


# ==========================================
# 页面路由
# ==========================================
@app.route('/api/shared/update', methods=['POST'])
def update_shared_data():
    data = request.get_json(silent=True) or {}
    with data_lock:
        for key in data:
            if key in shared_data:
                shared_data[key] = data[key]
    return jsonify(success=True)

@app.route('/api/shared/get')
def get_shared_data():
    with data_lock:
        return jsonify(dict(shared_data))


@app.route('/')
@app.route('/index.html')
def index():
    return render_template('index.html')


@app.route('/live_room.html')
def live_room():
    return render_template('live_room.html')


@app.route('/admin_gateway.html')
def admin_gateway():
    return render_template('admin_gateway.html')


@app.route('/admin_dashboard.html')
def admin_dashboard():
    if not is_admin_authenticated():
        return redirect('/admin_gateway.html')
    return render_template('admin_dashboard.html')


# ==========================================
# 鉴权 / 状态 接口
# ==========================================
@app.route('/api/guest_login', methods=['POST'])
def guest_login():
    data = request.get_json(silent=True) or {}
    username = (data.get('username') or '').strip()
    password = (data.get('password') or '').strip()
    if not username:
        return jsonify(success=False, message="请输入学号 / 校园通行证")
    if password != GUEST_PASSWORD:
        return jsonify(success=False, message="验证密钥错误")
    session['guest_username'] = username
    session['guest_authenticated_at'] = time.time()
    return jsonify(success=True, message="安全连接已建立", username=username)


@app.route('/api/face_verify', methods=['POST'])
def face_verify():
    success, message = face_login_manager.run_scan(
        broadcaster.get_face_state, scan_seconds=FACE_LOGIN_SCAN_SECONDS
    )
    if success:
        session['admin_authenticated_at'] = time.time()
    return jsonify({"success": success, "message": message})


@app.route('/api/whoami')
def whoami():
    if is_admin_authenticated():
        return jsonify(role='director', username='ROOT_DIRECTOR')
    if is_guest_authenticated():
        return jsonify(role='audience', username=session.get('guest_username', '观众'))
    return jsonify(role=None)


@app.route('/api/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify(success=True)


# ==========================================
# 推流开关 + 状态
# ==========================================
@app.route('/api/stream/start', methods=['POST'])
def stream_start():
    if not is_admin_authenticated():
        return jsonify(success=False, message="无导播权限"), 403
    broadcaster.set_live(True)
    return jsonify(success=True, live=True)


@app.route('/api/stream/stop', methods=['POST'])
def stream_stop():
    if not is_admin_authenticated():
        return jsonify(success=False, message="无导播权限"), 403
    broadcaster.set_live(False)
    return jsonify(success=True, live=False)


@app.route('/api/stream/status')
def stream_status():
    return jsonify(live=broadcaster.is_live())


@app.route('/video_feed')
def video_feed():
    authed = is_guest_authenticated()
    return Response(generate_frames(authed),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/camera_preview')
def camera_preview():
    return Response(generate_raw_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ==========================================
# 预监机位 MJPEG 端点（增加推流闸门）
# ==========================================
@app.route('/pvw_feed/<int:slot>')
def pvw_feed(slot):
    if slot < 0 or slot > 2:
        return "Invalid slot", 400
    if not is_admin_authenticated():
        def gen_denied():
            while True:
                chunk = broadcaster.get_standby_jpeg("ADMIN  ONLY")
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + chunk + b'\r\n')
                time.sleep(0.5)
        return Response(gen_denied(), mimetype='multipart/x-mixed-replace; boundary=frame')

    def gen_pvw():
        while True:
            if not broadcaster.is_live():
                chunk = broadcaster.get_pvw_standby_jpeg("OFFLINE")
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + chunk + b'\r\n')
                time.sleep(0.5)
                continue

            with broadcaster.lock:
                fid = broadcaster.slot_fids[slot] if slot < len(broadcaster.slot_fids) else None
                if fid is not None and fid in broadcaster.pvw_frames:
                    chunk = broadcaster.pvw_frames[fid]
                else:
                    chunk = broadcaster.get_pvw_standby_jpeg(f"PREVIEW {slot+1}")
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + chunk + b'\r\n')
            time.sleep(0.04)
    return Response(gen_pvw(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/director/lock/<int:slot>', methods=['POST'])
def lock_slot(slot):
    if not is_admin_authenticated():
        return jsonify(success=False, message="无导播权限"), 403
    success = broadcaster.lock_face(slot)
    if success:
        return jsonify(success=True, slot=slot)
    else:
        return jsonify(success=False, message="该机位当前无有效人脸")

@app.route('/api/director/unlock', methods=['POST'])
def unlock():
    if not is_admin_authenticated():
        return jsonify(success=False, message="无导播权限"), 403
    broadcaster.unlock_face()
    return jsonify(success=True)

@app.route('/api/director/wide_mode', methods=['POST'])
def toggle_wide_mode():
    if not is_admin_authenticated():
        return jsonify(success=False, message="无导播权限"), 403
    data = request.get_json(silent=True) or {}
    enable = data.get('enable', False)
    broadcaster.wide_mode = bool(enable)
    return jsonify(success=True, wide_mode=broadcaster.wide_mode)
# ==========================================
# 🤖 DEEPSEEK 大模型云边协同网关
# ==========================================
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")  # 从环境变量读取，请勿硬编码密钥
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

@app.route('/api/ai_chat', methods=['POST'])
def ai_chat():
    data = request.get_json(silent=True) or {}
    question = data.get('question', '').strip()
    user = data.get('user', '未知观众')
    
    # 接收前端传来的真实上下文
    topic = data.get('topic', '未知辩题')
    pro = data.get('pro', '未知正方')
    con = data.get('con', '未知反方')
    
    if not question:
        return jsonify(success=False, message="提问内容不可为空"), 400
    if not DEEPSEEK_API_KEY:
        return jsonify(success=False, message="AI 服务未配置，请设置环境变量 DEEPSEEK_API_KEY"), 503

    # 重构核心系统提示词（System Prompt）
    # 彻底抹除“思辨火花”等导致模型发散的指令，强制设定为接地气的场控助手
    sys_prompt = (
        f"你是直播间的AI智能场控。当前辩论赛的辩题是：【{topic}】。"
        f"正方代表：{pro}，反方代表：{con}。"
        f"请遵循以下绝对指令：\n"
        f"1. 用自然、接地气、口语化的语言回答观众[{user}]的提问，绝对不要使用晦涩的成语或故作高深。\n"
        f"2. 如果观众发送无意义的字符（如数字1、问号、纯表情），请幽默地提醒他们输入完整问题。\n"
        f"3. 你的回答必须简短有力，严格控制在50字以内。"
    )

    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": question}
        ],
        "temperature": 0.5,  # 降低随机性（Temperature从0.7降到0.5），使回答更严谨求实
        "max_tokens": 100
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}"
    }

    try:
        # 发起代理请求，设置 8 秒强超时，防止树莓派线程无限挂起
        response = requests.post(DEEPSEEK_API_URL, json=payload, headers=headers, timeout=8)
        res_json = response.json()
        
        if 'choices' in res_json:
            answer = res_json['choices'][0]['message']['content'].strip()
            return jsonify(success=True, answer=answer)
        else:
            return jsonify(success=False, message="云端鉴权拒绝或配额耗尽"), 500
            
    except requests.exceptions.Timeout:
        return jsonify(success=False, message="边缘信道阻塞，云端大模型请求超时"), 504
    except Exception as e:
        print(f"[AI Gateway Error]: {str(e)}")
        return jsonify(success=False, message="大模型网关链路异常"), 500


if __name__ == '__main__':
    broadcaster.start()
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)