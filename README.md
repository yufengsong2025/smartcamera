# 🎥 SmartCamera — 智能自动导播系统

基于 **云边协同** 架构的轻量级自动切镜导播系统，专为树莓派等低算力边缘设备设计，实现低延迟、高抗噪的自动导播，配合 Web 服务提供实时多端互动。

## ✨ 核心特性

- **五级视觉管线**：人脸检测 → ID 追踪 → 发言检测 → 导播决策 → PTZ 平滑裁剪
- **动态信噪比 (SNR)**：自动适应环境光照，无需手动调整发言阈值
- **3D 几何指纹纠偏**：多人交叉时通过 468 点人脸网格比对防止 ID 跳变
- **侧脸透视补偿**：自动修正侧脸时 MAR（嘴唇纵横比）的虚高问题
- **三路预监 (PVW)**：实时生成 3 个分机位特写，支持手动锁定
- **活体检测登录**：EAR 眨眼检测 + 可选 3D 几何指纹身份验证
- **MJPEG 广播架构**：一源多路视频流分发，多客户端互不干扰
- **AI 智能场控**：对接 DeepSeek 大模型，观众可与赛事智能互动

## 🏗️ 系统架构

```
[USB 摄像头] → CameraBroadcaster (独立推理线程)
                    │
    ┌───────────────┼───────────────┐
    ▼               ▼               ▼
[FaceTracker]  [FaceIDTracker]  [SpeakerDetector]
(MediaPipe)    (质心+3D比对)    (ROI裁剪+MAR)
    │               │               │
    └───────────────┼───────────────┘
                    ▼
          [DirectorStateMachine]
            (动态SNR决策)
                    │
                    ▼
          [FrameTransformer]
           (PTZ平滑裁剪)
                    │
                    ▼
               PGM 输出 ──→ /video_feed (MJPEG)
               PVW 输出 ──→ /pvw_feed/<slot> (MJPEG)
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- 树莓派 / Windows / macOS / Linux
- USB 摄像头

### 安装

```bash
# 克隆仓库
git clone https://github.com/yufengsong2025/smartcamera.git
cd smartcamera

# 安装依赖
pip install flask opencv-python mediapipe numpy requests

# （可选）虚拟摄像头支持
pip install pyvirtualcam

# 复制配置文件
cp config.example.json config.json
```

### 配置 AI 场控（可选）

```bash
# 设置 DeepSeek API Key 环境变量
export DEEPSEEK_API_KEY="sk-your-key-here"
```

### 运行

```bash
python main.py
```

启动后访问 `http://localhost:5000`，进入导播后台开始直播。

### 人脸档案录入（可选）

```bash
# 需要先在 config.json 中设置 face_login.mode = "identity"
python -m stagecam.enroll_face
```

## 📁 项目结构

```
smartcamera/
├── main.py                     # Flask 后端 + 摄像头广播线程
├── stagecam/                   # 视觉算法核心包
│   ├── face_tracker.py         # Stage 1: MediaPipe 人脸检测
│   ├── id_tracker.py           # Stage 2: 跨帧身份追踪 + 3D 几何纠偏
│   ├── speaker_detector.py     # Stage 3: ROI 裁剪 + MAR 发言检测
│   ├── director.py             # Stage 4: 动态 SNR 导播状态机
│   ├── frame_transformer.py    # Stage 5: PTZ 模拟与平滑裁剪
│   ├── face_login.py           # 活体检测 + 几何指纹身份验证
│   ├── enroll_face.py          # 人脸档案录入（离线脚本）
│   └── config_manager.py       # JSON 配置管理
├── templates/                  # 前端页面
│   ├── index.html              # 场景选择页
│   ├── live_room.html          # 观众端直播室
│   ├── admin_gateway.html      # 管理员登录网关
│   └── admin_dashboard.html    # 导播后台
└── static/                     # 静态资源（图标、背景图）
```

## 🎛️ 关键配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `camera.width/height` | 640×480 | 摄像头分辨率 |
| `algorithm.sample_every` | 3 | 稀疏采样间隔（帧） |
| `algorithm.variance_threshold` | 0.0015 | 发言方差阈值 |
| `algorithm.cooldown_seconds` | 1.8 | 单人发言冷却验证 |
| `algorithm.hold_seconds` | 1.0 | 沉默宽容期 |
| `face_login.mode` | any_face | 登录模式 (any_face/identity) |

## 📡 API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/video_feed` | GET | 主画面 MJPEG 流 (PGM) |
| `/pvw_feed/<slot>` | GET | 预监机位 MJPEG 流 (PVW) |
| `/camera_preview` | GET | 原始摄像头 MJPEG 流 |
| `/api/stream/start` | POST | 开始推流 |
| `/api/stream/stop` | POST | 停止推流 |
| `/api/shared/update` | POST | 更新共享状态（弹幕/送礼/投票） |
| `/api/shared/get` | GET | 获取共享状态 |
| `/api/ai_chat` | POST | AI 场控问答 |
| `/api/face_verify` | POST | 人脸登录验证 |

## ⚠️ 安全说明

- 请勿将 `face_profile.json` 和 `config.json` 提交到公开仓库
- DeepSeek API Key 通过环境变量 `DEEPSEEK_API_KEY` 传入，切勿硬编码
- 默认访客密码请在部署后立即修改

## 📄 License

MIT License
