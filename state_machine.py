"""
CalmDesk - 状态机模块

根据人脸/皱眉信号驱动 UI 与音频提醒逻辑。
时间一律使用 time.monotonic() 秒。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, List, Optional, Tuple
from collections import deque


class CalmDeskState(str, Enum):
    NO_FACE = "NO_FACE"
    NORMAL = "NORMAL"
    MILD_TENSION = "MILD_TENSION"
    SUSTAINED_TENSION = "SUSTAINED_TENSION"
    ACCUMULATED_REMINDER = "ACCUMULATED_REMINDER"
    RECOVERY = "RECOVERY"


@dataclass(frozen=True)
class StateMachineConfig:
    mild_trigger_seconds: float
    sustained_trigger_seconds: float
    recovery_seconds: float
    accumulation_window_seconds: float
    accumulation_threshold_seconds: float


# 正常模式 / Demo 模式默认参数
NORMAL_MODE_CONFIG = StateMachineConfig(
    mild_trigger_seconds=3.0,
    sustained_trigger_seconds=8.0,
    recovery_seconds=2.0,
    accumulation_window_seconds=300.0,
    accumulation_threshold_seconds=60.0,
)

DEMO_MODE_CONFIG = StateMachineConfig(
    mild_trigger_seconds=0.5,
    sustained_trigger_seconds=1.0,
    recovery_seconds=1.0,
    accumulation_window_seconds=30.0,
    accumulation_threshold_seconds=8.0,
)


@dataclass
class StateMachineOutput:
    current_state: CalmDeskState
    should_play_audio: bool
    breathing_active: bool
    display_level: float
    continuous_frown_seconds: float
    continuous_relax_seconds: float
    window_frown_seconds: float
    debug_info: dict = field(default_factory=dict)


@dataclass
class _FrownSegment:
    start: float
    end: float  # 进行中的片段 end 随时间更新


class CalmDeskStateMachine:
    """
    CalmDesk 状态机。

    每次调用 update() 传入当前帧信号与 monotonic 时间。
    首次调用时 dt=0，不产生时长累计。
    """

    def __init__(
        self,
        config: Optional[StateMachineConfig] = None,
        *,
        demo_mode: bool = False,
    ) -> None:
        self.config = config or (DEMO_MODE_CONFIG if demo_mode else NORMAL_MODE_CONFIG)
        self.demo_mode = demo_mode

        self.state = CalmDeskState.NO_FACE
        self._last_time: Optional[float] = None

        self.continuous_frown_seconds = 0.0
        self.continuous_relax_seconds = 0.0

        self._segments: Deque[_FrownSegment] = deque()
        self._active_segment: Optional[_FrownSegment] = None

        # 累计提醒周期内是否已播放过音频
        self._audio_played_this_cycle = False

    def reset(self) -> None:
        """重置状态与计时（切换用户/重新开始时调用）。"""
        self.state = CalmDeskState.NO_FACE
        self._last_time = None
        self.continuous_frown_seconds = 0.0
        self.continuous_relax_seconds = 0.0
        self._segments.clear()
        self._active_segment = None
        self._audio_played_this_cycle = False

    def _dt(self, current_time: float) -> float:
        if self._last_time is None:
            self._last_time = current_time
            return 0.0
        dt = current_time - self._last_time
        self._last_time = current_time
        if dt < 0:
            return 0.0
        return dt

    def _close_active_segment(self, end_time: float) -> None:
        if self._active_segment is not None:
            self._active_segment.end = end_time
            self._segments.append(self._active_segment)
            self._active_segment = None

    def _start_frown_segment(self, start_time: float) -> None:
        if self._active_segment is None:
            self._active_segment = _FrownSegment(start=start_time, end=start_time)

    def _prune_segments(self, current_time: float) -> None:
        cutoff = current_time - self.config.accumulation_window_seconds
        while self._segments and self._segments[0].end < cutoff:
            self._segments.popleft()

    def _segment_overlap(self, seg: _FrownSegment, window_start: float, now: float) -> float:
        start = max(seg.start, window_start)
        end = min(seg.end, now)
        return max(0.0, end - start)

    def window_frown_seconds(self, current_time: float) -> float:
        """统计窗口内累计皱眉时长（秒）。"""
        window_start = current_time - self.config.accumulation_window_seconds
        total = 0.0
        for seg in self._segments:
            total += self._segment_overlap(seg, window_start, current_time)
        if self._active_segment is not None:
            total += self._segment_overlap(self._active_segment, window_start, current_time)
        return total

    def _accumulate_frown_time(self, is_frowning: bool, current_time: float, dt: float) -> None:
        if is_frowning:
            self._start_frown_segment(current_time)
            if self._active_segment is not None and dt > 0:
                self._active_segment.end = current_time
        else:
            self._close_active_segment(current_time)
        self._prune_segments(current_time)

    def _reset_reminder_cycle(self) -> None:
        """用户充分恢复后，允许进入下一个累计提醒周期。"""
        self._audio_played_this_cycle = False
        self._segments.clear()
        self._active_segment = None

    def _compute_display_level(
        self,
        frown_score: float,
        is_frowning: bool,
    ) -> float:
        cfg = self.config
        s = self.state

        if s == CalmDeskState.NO_FACE:
            return 0.0
        if s == CalmDeskState.NORMAL:
            return 0.0
        if s == CalmDeskState.RECOVERY:
            # 从紧张态回落，display 逐步降低
            progress = min(1.0, self.continuous_relax_seconds / max(cfg.recovery_seconds, 1e-6))
            return max(0.0, 0.5 * (1.0 - progress))

        if s == CalmDeskState.MILD_TENSION:
            t = min(1.0, self.continuous_frown_seconds / max(cfg.mild_trigger_seconds, 1e-6))
            return float(min(0.55, 0.25 + 0.3 * t + 0.2 * frown_score))

        if s == CalmDeskState.SUSTAINED_TENSION:
            t = min(
                1.0,
                (self.continuous_frown_seconds - cfg.sustained_trigger_seconds)
                / max(cfg.sustained_trigger_seconds, 1e-6),
            )
            return float(min(0.95, 0.55 + 0.25 * t + 0.2 * frown_score))

        if s == CalmDeskState.ACCUMULATED_REMINDER:
            return 1.0

        return float(max(0.0, min(1.0, frown_score)))

    def update(
        self,
        *,
        face_present: bool,
        is_frowning: bool,
        frown_score: float,
        current_time: float,
    ) -> StateMachineOutput:
        dt = self._dt(current_time)
        should_play_audio = False
        prev_state = self.state

        frown_score = float(max(0.0, min(1.0, frown_score)))

        # ---------- 累计皱眉片段（用于窗口统计）----------
        if face_present:
            self._accumulate_frown_time(is_frowning, current_time, dt)
        else:
            self._close_active_segment(current_time)

        window_sec = self.window_frown_seconds(current_time) if face_present else 0.0

        # ---------- 连续皱眉 / 放松计时 ----------
        if not face_present:
            self.continuous_frown_seconds = 0.0
            self.continuous_relax_seconds = 0.0
        elif is_frowning:
            self.continuous_frown_seconds += dt
            self.continuous_relax_seconds = 0.0
        else:
            self.continuous_relax_seconds += dt
            self.continuous_frown_seconds = 0.0

        cfg = self.config

        # ---------- 状态转移 ----------
        if not face_present:
            self.state = CalmDeskState.NO_FACE
        elif self.state == CalmDeskState.NO_FACE:
            self.state = CalmDeskState.NORMAL

        elif self.state == CalmDeskState.NORMAL:
            if is_frowning and self.continuous_frown_seconds >= cfg.mild_trigger_seconds:
                self.state = CalmDeskState.MILD_TENSION

        elif self.state == CalmDeskState.MILD_TENSION:
            if not is_frowning:
                self.state = CalmDeskState.RECOVERY
            elif self.continuous_frown_seconds >= cfg.sustained_trigger_seconds:
                self.state = CalmDeskState.SUSTAINED_TENSION

        elif self.state == CalmDeskState.SUSTAINED_TENSION:
            if not is_frowning:
                self.state = CalmDeskState.RECOVERY
            elif (
                not self._audio_played_this_cycle
                and window_sec >= cfg.accumulation_threshold_seconds
            ):
                self.state = CalmDeskState.ACCUMULATED_REMINDER
                should_play_audio = True
                self._audio_played_this_cycle = True

        elif self.state == CalmDeskState.ACCUMULATED_REMINDER:
            if not is_frowning:
                self.state = CalmDeskState.RECOVERY

        elif self.state == CalmDeskState.RECOVERY:
            if is_frowning:
                # 恢复未完成再次皱眉，回到轻度紧张
                self.state = CalmDeskState.MILD_TENSION
                self.continuous_relax_seconds = 0.0
            elif self.continuous_relax_seconds >= cfg.recovery_seconds:
                self.state = CalmDeskState.NORMAL
                self._reset_reminder_cycle()

        # 从其他状态再次进入 NORMAL 时也重置周期（防御性）
        if self.state == CalmDeskState.NORMAL and prev_state not in (
            CalmDeskState.NORMAL,
            CalmDeskState.NO_FACE,
        ):
            self._reset_reminder_cycle()

        breathing_active = self.state in (
            CalmDeskState.SUSTAINED_TENSION,
            CalmDeskState.ACCUMULATED_REMINDER,
        )

        display_level = self._compute_display_level(frown_score, is_frowning)

        debug = {
            "prev_state": prev_state.value,
            "demo_mode": self.demo_mode,
            "is_frowning": is_frowning,
            "face_present": face_present,
            "frown_score": frown_score,
            "dt": dt,
            "audio_played_this_cycle": self._audio_played_this_cycle,
            "thresholds": {
                "mild_trigger_seconds": cfg.mild_trigger_seconds,
                "sustained_trigger_seconds": cfg.sustained_trigger_seconds,
                "recovery_seconds": cfg.recovery_seconds,
                "accumulation_window_seconds": cfg.accumulation_window_seconds,
                "accumulation_threshold_seconds": cfg.accumulation_threshold_seconds,
            },
        }

        return StateMachineOutput(
            current_state=self.state,
            should_play_audio=should_play_audio,
            breathing_active=breathing_active,
            display_level=display_level,
            continuous_frown_seconds=self.continuous_frown_seconds,
            continuous_relax_seconds=self.continuous_relax_seconds,
            window_frown_seconds=window_sec,
            debug_info=debug,
        )


def config_for_mode(*, demo_mode: bool) -> StateMachineConfig:
    return DEMO_MODE_CONFIG if demo_mode else NORMAL_MODE_CONFIG
