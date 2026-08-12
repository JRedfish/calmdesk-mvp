"""
CalmDesk - 摄像头 + Face Mesh + 皱眉检测（后台 QThread）
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
from PySide6.QtCore import QMutex, QMutexLocker, QThread, Signal

from frown_detector import BaselineState, FrownDetector, FrownDetectorConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectionSnapshot:
    """检测线程 -> UI 线程的只读快照。"""

    face_present: bool
    frown_score: float
    is_frowning: bool
    baseline_state: str
    calibration_progress: float
    timestamp: float


class VisionWorker(QThread):
    """
    在后台线程读取摄像头并运行 Face Mesh + FrownDetector。

    Signals:
        snapshot(DetectionSnapshot)
        status(str) — 非致命状态提示
        error(str) — 致命错误（摄像头不可用等）
    """

    snapshot = Signal(object)
    status = Signal(str)
    error = Signal(str)

    def __init__(
        self,
        *,
        camera_index: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._camera_index = camera_index
        self._running = True
        self._recalibrate_pending = False
        self._mutex = QMutex()

    def stop(self) -> None:
        self._running = False

    def request_recalibrate(self) -> None:
        with QMutexLocker(self._mutex):
            self._recalibrate_pending = True

    def _take_recalibrate(self) -> bool:
        with QMutexLocker(self._mutex):
            if self._recalibrate_pending:
                self._recalibrate_pending = False
                return True
            return False

    def run(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        face_mesh = None

        try:
            cap = self._open_camera(self._camera_index)
            if cap is None:
                self.error.emit("无法打开摄像头，请检查连接与权限。")
                return

            mp_face_mesh = mp.solutions.face_mesh
            face_mesh = mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

            detector = FrownDetector(FrownDetectorConfig())
            detector.start_calibration()
            self.status.emit("正在进行 baseline 校准，请自然看向屏幕…")

            fail_reads = 0
            while self._running:
                if self._take_recalibrate():
                    detector.start_calibration()
                    self.status.emit("重新校准中，请放松眉部并看向屏幕…")

                ok, frame = cap.read()
                if not ok or frame is None:
                    fail_reads += 1
                    if fail_reads > 60:
                        self.status.emit("摄像头读帧失败，正在重试…")
                        fail_reads = 0
                    time.sleep(0.02)
                    continue
                fail_reads = 0

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                landmarks = None
                try:
                    results = face_mesh.process(rgb)
                    if results.multi_face_landmarks:
                        landmarks = results.multi_face_landmarks[0].landmark
                except Exception as exc:
                    logger.warning("Face Mesh 处理异常: %s", exc)

                try:
                    frown_result = detector.update(landmarks, w, h)
                except Exception as exc:
                    logger.warning("皱眉检测异常: %s", exc)
                    frown_result = None

                face_present = landmarks is not None
                if frown_result is not None:
                    snap = DetectionSnapshot(
                        face_present=face_present,
                        frown_score=frown_result.frown_score,
                        is_frowning=frown_result.is_frowning,
                        baseline_state=frown_result.debug_info.get(
                            "baseline_state", BaselineState.PENDING.value
                        ),
                        calibration_progress=float(
                            frown_result.debug_info.get("calibration_progress", 0.0)
                        ),
                        timestamp=time.monotonic(),
                    )
                else:
                    snap = DetectionSnapshot(
                        face_present=False,
                        frown_score=0.0,
                        is_frowning=False,
                        baseline_state=BaselineState.PENDING.value,
                        calibration_progress=0.0,
                        timestamp=time.monotonic(),
                    )

                self.snapshot.emit(snap)

                if (
                    detector.baseline_state == BaselineState.READY
                    and snap.baseline_state == BaselineState.READY.value
                ):
                    pass  # 校准完成后的常规帧
                elif detector.baseline_state == BaselineState.CALIBRATING:
                    prog = int(detector.calibration_progress() * 100)
                    if prog % 20 == 0:
                        self.status.emit(f"校准进度约 {prog}%")

                # ~30fps 上限，降低 CPU
                time.sleep(0.033)

        except Exception as exc:
            logger.exception("视觉线程异常")
            self.error.emit(f"视觉线程异常: {exc}")
        finally:
            if face_mesh is not None:
                try:
                    face_mesh.close()
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            logger.info("视觉线程已结束")

    @staticmethod
    def _open_camera(index: int) -> Optional[cv2.VideoCapture]:
        try:
            if sys.platform == "win32":
                cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(index)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(index)
            if not cap.isOpened():
                return None
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
        except Exception as exc:
            logger.warning("打开摄像头失败: %s", exc)
            return None
