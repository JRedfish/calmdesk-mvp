"""
CalmDesk - Windows 音频管理（winsound + wav）

优先使用标准库 winsound 播放 .wav 文件。
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import wave
from typing import Optional

logger = logging.getLogger(__name__)

if sys.platform == "win32":
    import winsound
else:
    winsound = None  # type: ignore


class AudioManager:
    """
    轻量 wav 播放器：静音开关、防叠音、安全降级。

    play_once 在已播放中会先 stop 再播新文件，避免多段音频叠加。
    """

    def __init__(self) -> None:
        self._muted = False
        self._lock = threading.RLock()
        self._playing = False
        self._play_thread: Optional[threading.Thread] = None
        self._current_path: Optional[str] = None

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self.stop()

    def is_muted(self) -> bool:
        return self._muted

    @property
    def is_playing(self) -> bool:
        return self._playing

    def stop(self) -> None:
        """停止当前播放。"""
        with self._lock:
            if sys.platform == "win32" and winsound is not None:
                try:
                    winsound.PlaySound(None, winsound.SND_PURGE)
                except RuntimeError as exc:
                    logger.debug("停止播放时异常（可忽略）: %s", exc)
            self._playing = False
            self._current_path = None

    def play_once(self, path: str) -> bool:
        """
        播放一次 wav。

        Returns:
            True 表示已开始播放；False 表示被静音、文件无效或非 Windows。
        """
        if self._muted:
            logger.debug("静音中，跳过播放: %s", path)
            return False

        if sys.platform != "win32" or winsound is None:
            logger.warning("当前系统非 Windows，无法使用 winsound 播放: %s", path)
            return False

        resolved = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(resolved):
            logger.warning(
                "音频文件不存在，已跳过播放。\n"
                "  路径: %s\n"
                "  请确认 assets 目录或 wav 文件已就位。",
                resolved,
            )
            return False

        if not resolved.lower().endswith(".wav"):
            logger.warning("仅支持 .wav 文件，已跳过: %s", resolved)
            return False

        with self._lock:
            if self._playing:
                self.stop()

            self._playing = True
            self._current_path = resolved
            thread = threading.Thread(
                target=self._play_worker,
                args=(resolved,),
                name="CalmDeskAudio",
                daemon=True,
            )
            self._play_thread = thread
            thread.start()

        logger.info("开始播放: %s", resolved)
        return True

    def _play_worker(self, path: str) -> None:
        try:
            # 同步播放（在独立线程中），便于准确维护 is_playing 状态
            winsound.PlaySound(path, winsound.SND_FILENAME)
        except RuntimeError as exc:
            logger.warning("播放失败: %s  (%s)", path, exc)
        finally:
            with self._lock:
                if self._current_path == path:
                    self._playing = False
                    self._current_path = None


def wav_duration_seconds(path: str) -> float:
    """读取 wav 时长（秒），供测试或 UI 使用。"""
    with wave.open(path, "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            return 0.0
        return frames / float(rate)


def create_silent_wav(path: str, *, duration_sec: float = 0.3, sample_rate: int = 22050) -> str:
    """
    生成极短的静音 wav，用于测试。
    返回写入的绝对路径。
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n_frames = int(sample_rate * duration_sec)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return os.path.abspath(path)
