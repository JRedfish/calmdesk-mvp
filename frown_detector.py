"""
CalmDesk - 皱眉分数检测模块

基于 MediaPipe Face Mesh 眉/眼区域几何特征，输出连续 frown_score (约 0~1)
与 is_frowning。不做情绪分类，仅检测眉间收紧 / 皱眉。

特征（均按脸宽尺度归一化）:
  - 双眉内侧距离
  - 左/右侧眉眼垂直距离

相对 baseline 特征变小时，皱眉程度升高。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# MediaPipe Face Mesh 关键点索引（以「本人」左右为准，与官方拓扑一致）
# ---------------------------------------------------------------------------
LEFT_BROW_INNER = 107
RIGHT_BROW_INNER = 336
LEFT_BROW_UPPER = 66
RIGHT_BROW_UPPER = 296
LEFT_EYE_UPPER = 386
RIGHT_EYE_UPPER = 159
LEFT_EYE_OUTER = 362
RIGHT_EYE_OUTER = 33
LEFT_CHEEK = 234
RIGHT_CHEEK = 454

REQUIRED_INDICES = (
    LEFT_BROW_INNER,
    RIGHT_BROW_INNER,
    LEFT_BROW_UPPER,
    RIGHT_BROW_UPPER,
    LEFT_EYE_UPPER,
    RIGHT_EYE_UPPER,
    LEFT_EYE_OUTER,
    RIGHT_EYE_OUTER,
    LEFT_CHEEK,
    RIGHT_CHEEK,
)


class BaselineState(str, Enum):
    PENDING = "pending"
    CALIBRATING = "calibrating"
    READY = "ready"


@dataclass
class FrownFeatures:
    """归一化后的几何特征（值越大通常表示越放松）。"""

    brow_inner_dist: float
    left_brow_eye_dist: float
    right_brow_eye_dist: float


@dataclass
class FrownBaseline:
    brow_inner_dist: float
    left_brow_eye_dist: float
    right_brow_eye_dist: float


@dataclass
class FrownResult:
    frown_score: float
    is_frowning: bool
    debug_info: Dict[str, Any]


def _landmark_xy(
    landmarks: Sequence[Any],
    index: int,
    width: int,
    height: int,
) -> Tuple[float, float]:
    lm = landmarks[index]
    return lm.x * width, lm.y * height


def _dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def extract_features(
    landmarks: Sequence[Any],
    frame_width: int,
    frame_height: int,
) -> Optional[FrownFeatures]:
    """
    从 Face Mesh landmarks 提取三个归一化特征。
    关键点不足或尺度无效时返回 None。
    """
    if landmarks is None or len(landmarks) <= max(REQUIRED_INDICES):
        return None

    try:
        left_inner = _landmark_xy(landmarks, LEFT_BROW_INNER, frame_width, frame_height)
        right_inner = _landmark_xy(landmarks, RIGHT_BROW_INNER, frame_width, frame_height)
        left_brow = _landmark_xy(landmarks, LEFT_BROW_UPPER, frame_width, frame_height)
        right_brow = _landmark_xy(landmarks, RIGHT_BROW_UPPER, frame_width, frame_height)
        left_eye = _landmark_xy(landmarks, LEFT_EYE_UPPER, frame_width, frame_height)
        right_eye = _landmark_xy(landmarks, RIGHT_EYE_UPPER, frame_width, frame_height)
        left_eye_outer = _landmark_xy(landmarks, LEFT_EYE_OUTER, frame_width, frame_height)
        right_eye_outer = _landmark_xy(landmarks, RIGHT_EYE_OUTER, frame_width, frame_height)
        left_cheek = _landmark_xy(landmarks, LEFT_CHEEK, frame_width, frame_height)
        right_cheek = _landmark_xy(landmarks, RIGHT_CHEEK, frame_width, frame_height)
    except (IndexError, AttributeError):
        return None

    eye_dist = _dist(left_eye_outer, right_eye_outer)
    face_width = _dist(left_cheek, right_cheek)
    scale = max(eye_dist, face_width * 0.85, 1e-6)

    brow_inner_dist = _dist(left_inner, right_inner) / scale
    # 眉在上、眼在下；y 增大向下，故 eye_y - brow_y 为正值，皱眉时变小
    left_brow_eye_dist = (left_eye[1] - left_brow[1]) / scale
    right_brow_eye_dist = (right_eye[1] - right_brow[1]) / scale

    if not np.isfinite([brow_inner_dist, left_brow_eye_dist, right_brow_eye_dist]).all():
        return None
    if brow_inner_dist <= 0 or left_brow_eye_dist <= 0 or right_brow_eye_dist <= 0:
        return None

    return FrownFeatures(
        brow_inner_dist=brow_inner_dist,
        left_brow_eye_dist=left_brow_eye_dist,
        right_brow_eye_dist=right_brow_eye_dist,
    )


@dataclass
class FrownDetectorConfig:
    baseline_seconds: float = 3.0
    # 相对 baseline 下降多少比例视为「满强度」皱眉分量（经验值，可调）
    drop_ratio_full: float = 0.13
    frown_threshold: float = 0.30
    ema_alpha: float = 0.25
    feature_weights: Tuple[float, float, float] = (0.45, 0.275, 0.275)


class FrownDetector:
    """
    皱眉检测器：先 baseline 校准，再逐帧输出分数。

    用法:
        detector = FrownDetector()
        detector.start_calibration()
        # 每帧:
        result = detector.update(landmarks, frame_w, frame_h)
    """

    def __init__(self, config: Optional[FrownDetectorConfig] = None) -> None:
        self.config = config or FrownDetectorConfig()
        self.baseline_state = BaselineState.PENDING
        self._calibration_start: Optional[float] = None
        self._calibration_samples: List[FrownFeatures] = []
        self.baseline: Optional[FrownBaseline] = None
        self._ema_score: Optional[float] = None

    @property
    def is_calibrated(self) -> bool:
        return self.baseline_state == BaselineState.READY and self.baseline is not None

    def start_calibration(self) -> None:
        """开始 baseline 采集（默认持续 baseline_seconds 秒）。"""
        self.baseline_state = BaselineState.CALIBRATING
        self._calibration_start = time.perf_counter()
        self._calibration_samples.clear()
        self.baseline = None
        self._ema_score = None

    def reset(self) -> None:
        self.baseline_state = BaselineState.PENDING
        self._calibration_start = None
        self._calibration_samples.clear()
        self.baseline = None
        self._ema_score = None

    def calibration_progress(self) -> float:
        """校准进度 0~1；未校准时返回 0。"""
        if self.baseline_state != BaselineState.CALIBRATING or self._calibration_start is None:
            return 0.0
        elapsed = time.perf_counter() - self._calibration_start
        return min(1.0, elapsed / self.config.baseline_seconds)

    def calibration_remaining(self) -> float:
        if self.baseline_state != BaselineState.CALIBRATING or self._calibration_start is None:
            return self.config.baseline_seconds
        elapsed = time.perf_counter() - self._calibration_start
        return max(0.0, self.config.baseline_seconds - elapsed)

    def _finish_calibration(self) -> None:
        if not self._calibration_samples:
            self.baseline_state = BaselineState.PENDING
            self._calibration_start = None
            return

        arr = np.array(
            [
                [
                    s.brow_inner_dist,
                    s.left_brow_eye_dist,
                    s.right_brow_eye_dist,
                ]
                for s in self._calibration_samples
            ],
            dtype=np.float64,
        )
        mean = arr.mean(axis=0)
        self.baseline = FrownBaseline(
            brow_inner_dist=float(mean[0]),
            left_brow_eye_dist=float(mean[1]),
            right_brow_eye_dist=float(mean[2]),
        )
        self.baseline_state = BaselineState.READY
        self._calibration_start = None
        self._calibration_samples.clear()

    def _feature_drop_score(self, current: float, baseline: float) -> float:
        """特征相对 baseline 变小越多，分数越高（0~1）。"""
        if baseline <= 1e-9:
            return 0.0
        drop = (baseline - current) / baseline
        if drop <= 0:
            return 0.0
        return float(np.clip(drop / self.config.drop_ratio_full, 0.0, 1.0))

    def _compute_raw_score(self, features: FrownFeatures) -> float:
        assert self.baseline is not None
        w1, w2, w3 = self.config.feature_weights
        s1 = self._feature_drop_score(features.brow_inner_dist, self.baseline.brow_inner_dist)
        s2 = self._feature_drop_score(features.left_brow_eye_dist, self.baseline.left_brow_eye_dist)
        s3 = self._feature_drop_score(features.right_brow_eye_dist, self.baseline.right_brow_eye_dist)
        return float(np.clip(w1 * s1 + w2 * s2 + w3 * s3, 0.0, 1.0))

    def _smooth(self, raw: float) -> float:
        if self._ema_score is None:
            self._ema_score = raw
        else:
            a = self.config.ema_alpha
            self._ema_score = a * raw + (1.0 - a) * self._ema_score
        return self._ema_score

    def update(
        self,
        landmarks: Optional[Sequence[Any]],
        frame_width: int,
        frame_height: int,
    ) -> FrownResult:
        """
        喂入一帧人脸关键点，返回皱眉结果。
        landmarks 为 None 或无效时安全降级（分数 0，不判定皱眉）。
        """
        debug: Dict[str, Any] = {
            "baseline_state": self.baseline_state.value,
            "face_ok": False,
            "reason": "",
        }

        if frame_width <= 0 or frame_height <= 0:
            debug["reason"] = "invalid_frame_size"
            return FrownResult(0.0, False, debug)

        features = None
        if landmarks is not None:
            features = extract_features(landmarks, frame_width, frame_height)

        if features is None:
            debug["reason"] = "landmarks_missing_or_invalid"
            return FrownResult(0.0, False, debug)

        debug["face_ok"] = True
        debug["current"] = {
            "brow_inner_dist": features.brow_inner_dist,
            "left_brow_eye_dist": features.left_brow_eye_dist,
            "right_brow_eye_dist": features.right_brow_eye_dist,
        }

        # ---------- baseline 校准阶段 ----------
        if self.baseline_state == BaselineState.CALIBRATING:
            self._calibration_samples.append(features)
            debug["calibration_progress"] = self.calibration_progress()
            debug["calibration_samples"] = len(self._calibration_samples)
            if self._calibration_start is not None:
                elapsed = time.perf_counter() - self._calibration_start
                if elapsed >= self.config.baseline_seconds:
                    self._finish_calibration()
                    debug["baseline_state"] = self.baseline_state.value
            if self.baseline is not None:
                debug["baseline"] = {
                    "brow_inner_dist": self.baseline.brow_inner_dist,
                    "left_brow_eye_dist": self.baseline.left_brow_eye_dist,
                    "right_brow_eye_dist": self.baseline.right_brow_eye_dist,
                }
            return FrownResult(0.0, False, debug)

        if self.baseline_state != BaselineState.READY or self.baseline is None:
            debug["reason"] = "baseline_not_ready"
            return FrownResult(0.0, False, debug)

        debug["baseline"] = {
            "brow_inner_dist": self.baseline.brow_inner_dist,
            "left_brow_eye_dist": self.baseline.left_brow_eye_dist,
            "right_brow_eye_dist": self.baseline.right_brow_eye_dist,
        }

        raw_score = self._compute_raw_score(features)
        smooth_score = self._smooth(raw_score)
        is_frowning = smooth_score >= self.config.frown_threshold

        debug["raw_score"] = raw_score
        debug["drop_components"] = {
            "brow_inner": self._feature_drop_score(
                features.brow_inner_dist, self.baseline.brow_inner_dist
            ),
            "left_brow_eye": self._feature_drop_score(
                features.left_brow_eye_dist, self.baseline.left_brow_eye_dist
            ),
            "right_brow_eye": self._feature_drop_score(
                features.right_brow_eye_dist, self.baseline.right_brow_eye_dist
            ),
        }
        debug["frown_threshold"] = self.config.frown_threshold

        return FrownResult(
            frown_score=float(np.clip(smooth_score, 0.0, 1.0)),
            is_frowning=is_frowning,
            debug_info=debug,
        )
