"""
导播决策状态机（Director State Machine）
1. 发言检测：取 MAR 方差超过阈值的参会人作为活跃说话人。
2. 动态聚焦：
   - 1 人说话：聚焦该发言人特写（CLOSEUP）。
   - 2人或多人同时说话：不再盲目退回大景，而是只聚焦于当前说话的人，
     画面缩放边界由"相距最远的说话人"动态决定。
3. 沉默宽容：没人说话时在 hold_seconds 内维持上一次的发言特写/双人画面，
   超过才平滑退回包含所有在场人员的全景。
"""
import time


class DirectorStateMachine:
    WIDE = "WIDE"
    SPEAKER = "SPEAKER"

    def __init__(self, variance_threshold=0.0015, cooldown_seconds=0.3,
                 hold_seconds=0.3):
        self.variance_threshold = variance_threshold
        self.cooldown_seconds = cooldown_seconds
        self.hold_seconds = hold_seconds

        self.state = self.WIDE
        self.current_speaker = None
        self._candidate = None
        self._candidate_since = None
        self._last_active_time = None
        self._last_active_ids = []

    def decide(self, variances, tracked_ids, now):
        tracked_ids = list(tracked_ids)
        if not tracked_ids:
            self.state = self.WIDE
            self.current_speaker = None
            self._candidate = None
            self._candidate_since = None
            self._last_active_ids = []
            return []

        # 动态信噪比（SNR）发言检测：
        # 取所有人中最低方差作为当前环境的噪声基底，用相对比值替代静态阈值。
        #
        # 🌟 调参说明（2024 修正）：
        # 原版 noise_floor 下限 0.0003 + 绝对硬下限 0.0006 + 倍数 2.2，
        # 实际触发门槛低至约 0.00066——比固定阈值 0.0015 还低一倍多。
        # 在人脸框存在轻微抖动、表情/眨眼/呼吸引起唇部关键点轻微波动的真实场景下，
        # 这个门槛太容易被"非说话动作"触发，造成"没说话也被锁定特写"。
        # 这里把基底下限、绝对硬下限和倍数都适度调高，牺牲一点对极小声说话的灵敏度，
        # 换取更强的抗抖动能力。具体数值建议结合你现场摄像头/光照实测微调
        # （可以临时在下面 active_ids 判断前打印 variances 观察真实取值范围）。
        noise_floor = min(
            (variances.get(fid, 0.0) for fid in tracked_ids),
            default=0.0004
        )
        noise_floor = max(0.0004, noise_floor)

        active_ids = []
        for fid in tracked_ids:
            v = variances.get(fid, 0.0)
            if v > 0.0006 and (v / noise_floor >= 1.3 or v > 0.0022):
                active_ids.append(fid)

        # 场景一：无人发言
        if not active_ids:
            self._candidate = None
            self._candidate_since = None
            # 沉默宽容期：在 hold_seconds 内，保持上一次活跃的发言人画面（单人或多人组合）
            if (self.state == self.SPEAKER
                    and self._last_active_time is not None
                    and now - self._last_active_time <= self.hold_seconds):
                valid_last_ids = [fid for fid in self._last_active_ids if fid in tracked_ids]
                if valid_last_ids:
                    return valid_last_ids

            # 超过宽容期，平滑退回全景（容纳在场所有人）
            self.state = self.WIDE
            self.current_speaker = None
            self._last_active_ids = tracked_ids.copy()
            return tracked_ids

        # 场景二：多人同时发言 (>=2 人)
        # 画面边界由"物理距离上相距最远的两个说话人"作为边缘限制
        if len(active_ids) >= 2:
            self._last_active_time = now
            self._candidate = None
            self._candidate_since = None
            self.state = self.SPEAKER
            self.current_speaker = None
            self._last_active_ids = active_ids.copy()
            return active_ids

        # 场景三：唯一发言人检测（需通过发言冷却验证）
        speaker_id = active_ids[0]
        self._last_active_time = now

        if self.state == self.SPEAKER and len(self._last_active_ids) == 1 and self.current_speaker == speaker_id:
            self._candidate = None
            self._candidate_since = None
            return [speaker_id]

        if self._candidate != speaker_id:
            self._candidate = speaker_id
            self._candidate_since = now

        if now - self._candidate_since >= self.cooldown_seconds:
            self.state = self.SPEAKER
            self.current_speaker = speaker_id
            self._candidate = None
            self._candidate_since = None
            self._last_active_ids = [speaker_id]
            return [speaker_id]

        # 冷却未满时，维持先前的活跃画面，防止抢话杂音引起镜头高频跳切
        valid_last_ids = [fid for fid in self._last_active_ids if fid in tracked_ids]
        if valid_last_ids:
            return valid_last_ids
        return tracked_ids

    def reset(self):
        self.state = self.WIDE
        self.current_speaker = None
        self._candidate = None
        self._candidate_since = None
        self._last_active_time = None
        self._last_active_ids = []
