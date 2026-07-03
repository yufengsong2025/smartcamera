"""
跨帧人脸身份追踪（ID Tracker）
用质心最近邻匹配维持稳定 ID，替代原来"按 x 坐标排序当下标"的方案。

当多人靠近导致质心距离模糊时（最近/次近距离之比 < ambiguity_ratio），
自动调用 3D 人脸网格几何比对做身份确认。日常场景走质心（零额外算力），
交叉/遮挡时才触发几何兜底。
"""
import itertools

from .speaker_detector import compute_face_similarity


class FaceIDTracker:
    def __init__(self, max_distance=80, missing_limit=10, ambiguity_ratio=2.0,
                 bbox_smooth_alpha=0.45):
        self.max_distance = max_distance
        self.missing_limit = missing_limit
        self.ambiguity_ratio = ambiguity_ratio
        # 🌟 新增：人脸框指数平滑系数（0~1）。
        # 原检测框是逐帧原始值，存在抖动；这个抖动会让 speaker_detector 的 ROI
        # 裁剪框跟着忽大忽小、忽左忽右，即使嘴巴完全没动也会产生虚假的 MAR 方差，
        # 是"没说话却被误判为发言"的常见来源之一。
        # alpha 越小越平滑（但跟手慢一点），越大越跟手（但抗抖动能力差）。
        # 建议范围 0.3~0.6，可结合实测效果调整。
        self.bbox_smooth_alpha = bbox_smooth_alpha
        self._next_id = itertools.count(1)
        self.tracks = {}

    @staticmethod
    def _center(bbox):
        x, y, w, h = bbox
        return (x + w / 2.0, y + h / 2.0)

    @staticmethod
    def _dist(p1, p2):
        return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5

    def _smooth_bbox(self, prev_bbox, new_bbox):
        if prev_bbox is None:
            return new_bbox
        a = self.bbox_smooth_alpha
        return tuple(
            int(prev_bbox[i] + (new_bbox[i] - prev_bbox[i]) * a)
            for i in range(4)
        )

    def update(self, bboxes, landmarks_list=None):
        """
        bboxes:        本帧检测到的所有人脸框 [(x,y,w,h), ...]
        landmarks_list: 可选，与本帧 bboxes 等长的 3D 网格列表 [landmarks, ...]。
                       提供后，质心模糊时自动用几何比对兜底。
        返回: {face_id: bbox}（bbox 已做指数平滑，用于下游裁剪/显示）
        """
        # 注意：质心匹配仍然使用原始检测框算出的中心点，平滑只作用于最终输出的 bbox，
        # 不影响身份匹配的实时性。
        centers = [self._center(b) for b in bboxes]

        candidate_pairs = []
        for tid, track in self.tracks.items():
            for di, c in enumerate(centers):
                d = self._dist(track['center'], c)
                if d <= self.max_distance:
                    candidate_pairs.append((d, tid, di))
        candidate_pairs.sort(key=lambda item: item[0])

        assigned_track_for_det = {}
        used_tracks = set()
        used_dets = set()
        for d, tid, di in candidate_pairs:
            if tid in used_tracks or di in used_dets:
                continue
            assigned_track_for_det[di] = tid
            used_tracks.add(tid)
            used_dets.add(di)

        # ---- 几何兜底：质心模糊时用 3D 网格比对确认身份 ----
        if landmarks_list is not None and len(landmarks_list) == len(bboxes):
            for di, bbox in enumerate(bboxes):
                best_tid = assigned_track_for_det.get(di)
                # 找出该检测与所有候选 track 的匹配距离
                matches_for_di = [(d, tid) for d, tid, cdi in candidate_pairs if cdi == di]
                if len(matches_for_di) < 2 or best_tid is None:
                    continue

                best_dist = next(d for d, tid in matches_for_di if tid == best_tid)
                # 检查是否有另一个 track 的距离与最佳距离接近（模糊区间）
                for alt_dist, alt_tid in matches_for_di:
                    if alt_tid == best_tid:
                        continue
                    if alt_tid not in self.tracks:
                        continue
                    if best_dist > 0 and alt_dist / best_dist < self.ambiguity_ratio:
                        # 质心距离过于接近，用几何特征做最终裁决
                        prev_lm = self.tracks[best_tid].get('landmarks')
                        alt_lm = self.tracks[alt_tid].get('landmarks')
                        curr_lm = landmarks_list[di]
                        if prev_lm is not None and alt_lm is not None:
                            d_best = compute_face_similarity(prev_lm, curr_lm)
                            d_alt = compute_face_similarity(alt_lm, curr_lm)
                            if d_alt < d_best:
                                # 几何特征表明 alt_tid 才是正确匹配，交换
                                assigned_track_for_det[di] = alt_tid
                                used_tracks.discard(best_tid)
                                used_tracks.add(alt_tid)
                                # 原 best_tid 被释放，可被其他检测重新匹配
                                for odi in assigned_track_for_det:
                                    if odi != di and assigned_track_for_det[odi] == best_tid:
                                        break
                                else:
                                    used_tracks.discard(best_tid)
                        break  # 每个检测只处理一次模糊

        new_tracks = {}

        for di, bbox in enumerate(bboxes):
            tid = assigned_track_for_det.get(di)
            if tid is None:
                tid = next(self._next_id)

            prev_bbox = self.tracks.get(tid, {}).get('bbox')
            bbox_smoothed = self._smooth_bbox(prev_bbox, bbox)

            track_data = {'bbox': bbox_smoothed, 'center': centers[di], 'missing': 0}
            if landmarks_list is not None and di < len(landmarks_list):
                track_data['landmarks'] = landmarks_list[di]
            elif tid in self.tracks and 'landmarks' in self.tracks[tid]:
                track_data['landmarks'] = self.tracks[tid]['landmarks']
            new_tracks[tid] = track_data

        for tid, track in self.tracks.items():
            if tid in used_tracks:
                continue
            if track['missing'] + 1 <= self.missing_limit:
                new_tracks[tid] = {
                    'bbox': track['bbox'],
                    'center': track['center'],
                    'missing': track['missing'] + 1,
                }
                if 'landmarks' in track:
                    new_tracks[tid]['landmarks'] = track['landmarks']

        self.tracks = new_tracks
        return {tid: t['bbox'] for tid, t in self.tracks.items()}

    def reset(self):
        self.tracks = {}
