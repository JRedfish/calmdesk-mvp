"""
CalmDesk - 桌面置顶浮窗 UI（PySide6）

小型圆角陪伴组件：根据状态显示颜色、平滑过渡与呼吸动画。
"""

from __future__ import annotations

import math
import time
from enum import Enum
from typing import Optional

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QApplication, QMenu, QWidget


class OverlayState(str, Enum):
    NO_FACE = "no_face"
    NORMAL = "normal"
    MILD = "mild"
    SUSTAINED = "sustained"


# 视觉常量
WINDOW_WIDTH = 140
WINDOW_MAIN_HEIGHT = 140
DEBUG_BAND_HEIGHT = 54
WINDOW_SIZE = WINDOW_MAIN_HEIGHT  # 兼容旧引用
COLOR_GREEN = QColor(168, 235, 172)
COLOR_ORANGE = QColor(255, 168, 96)
COLOR_GRAY = QColor(165, 170, 180)
COLOR_BG = QColor(32, 36, 42)
INHALE_SECONDS = 4.0
EXHALE_SECONDS = 6.0
BREATH_CYCLE = INHALE_SECONDS + EXHALE_SECONDS
SCALE_MIN = 0.82
SCALE_MAX = 1.12
LEVEL_SMOOTH = 0.12


class CalmDeskOverlay(QWidget):
    """
    始终置顶的 CalmDesk 浮窗。

    Signals:
        mute_changed(bool)
        demo_mode_changed(bool)
        recalibrate_requested()
        quit_requested()
    """

    mute_changed = Signal(bool)
    demo_mode_changed = Signal(bool)
    recalibrate_requested = Signal()
    quit_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self._state = OverlayState.NORMAL
        self._display_level = 0.0
        self._target_level = 0.0
        self._muted = False
        self._demo_mode = False

        self._breath_phase = 0.0
        self._breath_scale = 1.0
        self._breath_label = ""
        self._breath_start = time.monotonic()

        self._drag_pos: Optional[QPoint] = None
        self._current_color = QColor(COLOR_GREEN)
        self._debug_lines: list[str] = ["CalmDesk", "state: -", "score: -"]

        self.setFixedSize(WINDOW_WIDTH, WINDOW_MAIN_HEIGHT + DEBUG_BAND_HEIGHT)
        self.setWindowTitle("CalmDesk")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

        self._build_context_menu()

    # ------------------------------------------------------------------ API
    def set_state(self, state: OverlayState, display_level: float = 0.0) -> None:
        """更新显示状态；display_level 0~1 用于颜色强度（mild/sustained）。"""
        self._state = state
        level = max(0.0, min(1.0, float(display_level)))

        if state == OverlayState.NO_FACE:
            self._target_level = 0.0
        elif state == OverlayState.NORMAL:
            self._target_level = 0.0
        elif state == OverlayState.MILD:
            self._target_level = max(0.35, level) if level > 0 else 0.45
        elif state == OverlayState.SUSTAINED:
            self._target_level = max(0.65, level) if level > 0 else 0.85

        self.update()

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if self._mute_action is not None:
            self._mute_action.setChecked(muted)

    def is_muted(self) -> bool:
        return self._muted

    def set_demo_mode(self, demo: bool) -> None:
        self._demo_mode = demo
        if self._demo_action is not None:
            self._demo_action.setChecked(demo)

    def is_demo_mode(self) -> bool:
        return self._demo_mode

    def set_debug_info(
        self,
        *,
        current_state: str,
        score: float,
        accumulated_frown_seconds: float,
        extra: str = "",
    ) -> None:
        """更新底部调试区文字。"""
        self._debug_lines = [
            f"state: {current_state}",
            f"score: {score:.2f}",
            f"accum: {accumulated_frown_seconds:.1f}s",
        ]
        if extra:
            self._debug_lines.append(extra[:28])
        self.update()

    @staticmethod
    def state_from_calm(
        calm_state_value: str,
        *,
        breathing_active: bool = False,
        display_level: float = 0.0,
    ) -> tuple[OverlayState, float]:
        """将 state_machine.CalmDeskState 映射为浮窗状态。"""
        mapping = {
            "NO_FACE": OverlayState.NO_FACE,
            "NORMAL": OverlayState.NORMAL,
            "MILD_TENSION": OverlayState.MILD,
            "RECOVERY": OverlayState.MILD,
            "SUSTAINED_TENSION": OverlayState.SUSTAINED,
            "ACCUMULATED_REMINDER": OverlayState.SUSTAINED,
        }
        ui_state = mapping.get(calm_state_value, OverlayState.NORMAL)
        if breathing_active and ui_state != OverlayState.SUSTAINED:
            ui_state = OverlayState.SUSTAINED
        return ui_state, display_level

    # ------------------------------------------------------------------ 菜单
    def _build_context_menu(self) -> None:
        self._context_menu = QMenu(self)
        self._context_menu.setStyleSheet(
            """
            QMenu { background: #2b3038; color: #e8eaed; border: 1px solid #454b57; }
            QMenu::item:selected { background: #3d4554; }
            """
        )

        self._mute_action = QAction("静音", self)
        self._mute_action.setCheckable(True)
        self._mute_action.triggered.connect(self._toggle_mute)
        self._context_menu.addAction(self._mute_action)

        self._demo_action = QAction("Demo 模式", self)
        self._demo_action.setCheckable(True)
        self._demo_action.triggered.connect(self._toggle_demo)
        self._context_menu.addAction(self._demo_action)

        self._context_menu.addSeparator()

        recal_action = QAction("重新校准", self)
        recal_action.triggered.connect(self.recalibrate_requested.emit)
        self._context_menu.addAction(recal_action)

        quit_action = QAction("退出", self)
        quit_action.triggered.connect(self._on_quit)
        self._context_menu.addAction(quit_action)

    def contextMenuEvent(self, event) -> None:
        self._context_menu.exec(event.globalPos())

    def _toggle_mute(self, checked: bool) -> None:
        self._muted = checked
        self.mute_changed.emit(checked)

    def _toggle_demo(self, checked: bool) -> None:
        self._demo_mode = checked
        self.demo_mode_changed.emit(checked)

    def _on_quit(self) -> None:
        self.quit_requested.emit()
        QApplication.instance().quit()

    # ------------------------------------------------------------------ 拖动
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_pos = None
        super().mouseReleaseEvent(event)

    # ------------------------------------------------------------------ 动画
    def _on_tick(self) -> None:
        self._display_level += (self._target_level - self._display_level) * LEVEL_SMOOTH
        if abs(self._target_level - self._display_level) < 0.002:
            self._display_level = self._target_level

        self._update_color()
        if self._state == OverlayState.SUSTAINED:
            self._update_breathing()
        else:
            self._breath_scale = 1.0
            self._breath_label = ""

        self.update()

    def _update_color(self) -> None:
        if self._state == OverlayState.NO_FACE:
            self._current_color = QColor(COLOR_GRAY)
            return

        t = self._display_level
        r = int(COLOR_GREEN.red() + (COLOR_ORANGE.red() - COLOR_GREEN.red()) * t)
        g = int(COLOR_GREEN.green() + (COLOR_ORANGE.green() - COLOR_GREEN.green()) * t)
        b = int(COLOR_GREEN.blue() + (COLOR_ORANGE.blue() - COLOR_GREEN.blue()) * t)
        self._current_color = QColor(r, g, b)

    def _update_breathing(self) -> None:
        elapsed = (time.monotonic() - self._breath_start) % BREATH_CYCLE
        if elapsed < INHALE_SECONDS:
            self._breath_label = "吸气"
            t = elapsed / INHALE_SECONDS
            ease = 0.5 - 0.5 * math.cos(t * math.pi)
            self._breath_scale = SCALE_MIN + (SCALE_MAX - SCALE_MIN) * ease
        else:
            self._breath_label = "呼气"
            t = (elapsed - INHALE_SECONDS) / EXHALE_SECONDS
            ease = 0.5 - 0.5 * math.cos(t * math.pi)
            self._breath_scale = SCALE_MAX - (SCALE_MAX - SCALE_MIN) * ease

    # ------------------------------------------------------------------ 绘制
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        main_h = float(WINDOW_MAIN_HEIGHT)
        margin = 10.0
        base_rect = QRectF(margin, margin, w - 2 * margin, main_h - 2 * margin)
        center = QPointF(base_rect.center().x(), base_rect.center().y())
        radius = min(base_rect.width(), base_rect.height()) / 2.0

        # 圆角底板（半透明深色，保证在任意壁纸上可读）
        panel = QRectF(4, 4, w - 8, h - 8)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(COLOR_BG)
        painter.setOpacity(0.92)
        painter.drawRoundedRect(panel, 18, 18)
        painter.setOpacity(1.0)

        # 主圆
        r = radius * self._breath_scale
        circle_rect = QRectF(center.x() - r, center.y() - r - 6, 2 * r, 2 * r)

        painter.setPen(QPen(QColor(255, 255, 255, 40), 2))
        painter.setBrush(self._current_color)
        painter.drawEllipse(circle_rect)

        # 状态角标
        badge = self._badge_text()
        if badge:
            painter.setPen(QColor(50, 52, 58))
            font = QFont("Microsoft YaHei UI", 7)
            painter.setFont(font)
            painter.drawText(QRectF(6, 6, 50, 16), Qt.AlignmentFlag.AlignLeft, badge)

        # Demo / 静音指示
        flags = []
        if self._demo_mode:
            flags.append("D")
        if self._muted:
            flags.append("M")
        if flags:
            painter.setPen(QColor(120, 125, 135))
            painter.drawText(QRectF(w - 28, 6, 24, 16), Qt.AlignmentFlag.AlignRight, "".join(flags))

        # 呼吸文字（主圆区底部）
        if self._state == OverlayState.SUSTAINED and self._breath_label:
            painter.setPen(QColor(240, 242, 245))
            font = QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold)
            painter.setFont(font)
            text_rect = QRectF(0, main_h - 36, w, 28)
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self._breath_label)

        # 调试区
        debug_top = main_h + 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(24, 26, 30))
        painter.drawRect(QRectF(4, debug_top, w - 8, DEBUG_BAND_HEIGHT - 4))
        painter.setPen(QColor(180, 185, 195))
        font = QFont("Consolas", 7)
        painter.setFont(font)
        y = debug_top + 12
        for line in self._debug_lines[:4]:
            painter.drawText(QRectF(8, y - 10, w - 16, 14), Qt.AlignmentFlag.AlignLeft, line)
            y += 13

    def _badge_text(self) -> str:
        if self._state == OverlayState.NO_FACE:
            return ""
        if self._state == OverlayState.NORMAL:
            return ""
        if self._state == OverlayState.MILD:
            return "·"
        return ""

    def show_at_corner(self, margin: int = 24) -> None:
        """显示在屏幕右下角（主屏）。"""
        screen = QApplication.primaryScreen()
        if screen is None:
            self.show()
            return
        geo = screen.availableGeometry()
        x = geo.right() - self.width() - margin
        y = geo.bottom() - self.height() - margin
        self.move(x, y)
        self.show()


def create_overlay() -> CalmDeskOverlay:
    """工厂：创建并定位到右下角。"""
    overlay = CalmDeskOverlay()
    overlay.show_at_corner()
    return overlay
