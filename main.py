#!/usr/bin/env python3
"""
CalmDesk MVP - 主程序

本地摄像头皱眉检测 + 状态机 + 置顶浮窗 + 音频提醒。

用法:
    python main.py
    python main.py --camera 1 --demo
"""

from __future__ import annotations

import argparse
import logging
import math
import struct
import sys
import time
import wave
from pathlib import Path

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from audio_manager import AudioManager
from frown_detector import BaselineState
from overlay_widget import CalmDeskOverlay, OverlayState
from state_machine import CalmDeskStateMachine, config_for_mode
from vision_worker import DetectionSnapshot, VisionWorker

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIO = APP_DIR / "assets" / "reminder.wav"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CalmDesk MVP")
    p.add_argument("--camera", type=int, default=0, help="摄像头索引")
    p.add_argument("--demo", action="store_true", help="启动时开启 Demo 模式")
    p.add_argument("--audio", type=str, default=str(DEFAULT_AUDIO), help="提醒 wav 路径")
    return p.parse_args()


def ensure_reminder_wav(path: Path) -> str:
    """若不存在则生成短促提示音 wav。"""
    path = path.resolve()
    if path.is_file():
        return str(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    rate = 22050
    duration = 0.4
    freq = 587.33  # D5
    n = int(rate * duration)
    samples = []
    for i in range(n):
        t = i / rate
        env = 1.0
        if t < 0.02:
            env = t / 0.02
        elif t > duration - 0.05:
            env = max(0.0, (duration - t) / 0.05)
        val = int(32767 * env * 0.35 * math.sin(2 * math.pi * freq * t))
        samples.append(struct.pack("<h", val))

    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"".join(samples))

    logger.info("已生成默认提醒音: %s", path)
    return str(path)


class CalmDeskController(QObject):
    """连接视觉线程、状态机、浮窗与音频。"""

    def __init__(
        self,
        *,
        camera_index: int = 0,
        demo_mode: bool = False,
        audio_path: str,
    ) -> None:
        super().__init__()
        self._demo_mode = demo_mode
        self._audio_path = audio_path
        self._last_status = ""
        self._last_snap: DetectionSnapshot | None = None

        self.overlay = CalmDeskOverlay()
        self.audio = AudioManager()
        self.state_machine = CalmDeskStateMachine(config=config_for_mode(demo_mode=demo_mode))

        self.overlay.set_demo_mode(demo_mode)
        self.overlay.set_state(OverlayState.NORMAL, 0.0)
        self.overlay.set_debug_info(
            current_state="INIT",
            score=0.0,
            accumulated_frown_seconds=0.0,
            extra="启动中…",
        )

        self.worker = VisionWorker(camera_index=camera_index)
        self.worker.snapshot.connect(self._on_snapshot, Qt.ConnectionType.QueuedConnection)
        self.worker.status.connect(self._on_status, Qt.ConnectionType.QueuedConnection)
        self.worker.error.connect(self._on_error, Qt.ConnectionType.QueuedConnection)

        self.overlay.mute_changed.connect(self._on_mute_changed)
        self.overlay.demo_mode_changed.connect(self._on_demo_changed)
        self.overlay.recalibrate_requested.connect(self._on_recalibrate)
        self.overlay.quit_requested.connect(self._on_quit)

    def start(self) -> None:
        self.overlay.show_at_corner()
        self.worker.start()
        logger.info("CalmDesk 已启动（demo=%s）", self._demo_mode)

    def _on_mute_changed(self, muted: bool) -> None:
        self.audio.set_muted(muted)
        logger.info("静音: %s", muted)

    def _on_demo_changed(self, demo: bool) -> None:
        self._demo_mode = demo
        self.state_machine = CalmDeskStateMachine(config=config_for_mode(demo_mode=demo))
        self.overlay.set_debug_info(
            current_state=self.state_machine.state.value,
            score=0.0,
            accumulated_frown_seconds=0.0,
            extra="Demo" if demo else "Normal",
        )
        logger.info("Demo 模式: %s", demo)

    def _on_recalibrate(self) -> None:
        self.worker.request_recalibrate()
        self.state_machine.reset()
        self.overlay.set_state(OverlayState.NORMAL, 0.0)
        self.overlay.set_debug_info(
            current_state="CALIBRATING",
            score=0.0,
            accumulated_frown_seconds=0.0,
            extra="重新校准",
        )
        logger.info("已请求重新校准")

    def _on_quit(self) -> None:
        self.shutdown()
        QApplication.instance().quit()

    def _on_status(self, message: str) -> None:
        if message == self._last_status:
            return
        self._last_status = message
        logger.info("%s", message)
        self.overlay.set_debug_info(
            current_state=self.state_machine.state.value,
            score=0.0,
            accumulated_frown_seconds=(
                self.state_machine.window_frown_seconds(time.monotonic())
                if self._last_snap is not None
                else 0.0
            ),
            extra=message[:28],
        )

    def _on_error(self, message: str) -> None:
        logger.error("%s", message)
        self.overlay.set_state(OverlayState.NO_FACE, 0.0)
        self.overlay.set_debug_info(
            current_state="ERROR",
            score=0.0,
            accumulated_frown_seconds=0.0,
            extra=message[:28],
        )
        QMessageBox.warning(self.overlay, "CalmDesk", message)

    def _on_snapshot(self, snap: object) -> None:
        if not isinstance(snap, DetectionSnapshot):
            return

        self._last_snap = snap
        try:
            sm_out = self.state_machine.update(
                face_present=snap.face_present,
                is_frowning=snap.is_frowning,
                frown_score=snap.frown_score,
                current_time=snap.timestamp,
            )
        except Exception as exc:
            logger.warning("状态机更新失败: %s", exc)
            return

        # 累计提醒音频
        if sm_out.should_play_audio:
            try:
                self.audio.play_once(self._audio_path)
            except Exception as exc:
                logger.warning("播放音频失败: %s", exc)

        # UI 状态映射
        if snap.baseline_state == BaselineState.CALIBRATING.value:
            ui_state = OverlayState.NORMAL if snap.face_present else OverlayState.NO_FACE
            extra = f"校准 {snap.calibration_progress * 100:.0f}%"
        elif not snap.face_present:
            ui_state = OverlayState.NO_FACE
            extra = ""
        else:
            ui_state, _ = CalmDeskOverlay.state_from_calm(
                sm_out.current_state.value,
                breathing_active=sm_out.breathing_active,
                display_level=sm_out.display_level,
            )
            extra = ""

        try:
            self.overlay.set_state(ui_state, sm_out.display_level)
            self.overlay.set_debug_info(
                current_state=sm_out.current_state.value,
                score=snap.frown_score,
                accumulated_frown_seconds=sm_out.window_frown_seconds,
                extra=extra,
            )
        except Exception as exc:
            logger.warning("UI 更新失败: %s", exc)

    def shutdown(self) -> None:
        self.worker.stop()
        if self.worker.isRunning():
            self.worker.wait(3000)
        self.audio.stop()
        logger.info("CalmDesk 已关闭")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    args = parse_args()
    audio_path = ensure_reminder_wav(Path(args.audio))

    app = QApplication(sys.argv)
    app.setApplicationName("CalmDesk")
    app.setQuitOnLastWindowClosed(True)

    controller = CalmDeskController(
        camera_index=args.camera,
        demo_mode=args.demo,
        audio_path=audio_path,
    )
    controller.start()

    code = app.exec()
    controller.shutdown()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
