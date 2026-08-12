#!/usr/bin/env python3
"""
CalmDesk 浮窗 UI 预览 Demo

手动切换 no_face / normal / mild / sustained，预览颜色与呼吸动画。

用法:
    python main_ui_demo.py

快捷键（焦点在控制面板时）:
    1 - no_face    2 - normal    3 - mild    4 - sustained
    Up/Down - 调节 display_level
    M - 静音       D - Demo 模式
    R - 重新校准（控制台提示）  Esc/Q - 退出
"""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from overlay_widget import CalmDeskOverlay, OverlayState


class ControlPanel(QMainWindow):
    def __init__(self, overlay: CalmDeskOverlay) -> None:
        super().__init__()
        self._overlay = overlay
        self._level = 0.5

        self.setWindowTitle("CalmDesk UI Demo 控制")
        self.setFixedSize(320, 280)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        layout.addWidget(QLabel("状态切换"))
        row = QHBoxLayout()
        self._group = QButtonGroup(self)
        states = [
            ("无人脸", OverlayState.NO_FACE),
            ("正常", OverlayState.NORMAL),
            ("轻度", OverlayState.MILD),
            ("持续", OverlayState.SUSTAINED),
        ]
        for i, (label, st) in enumerate(states):
            btn = QPushButton(label)
            btn.setCheckable(True)
            if i == 1:
                btn.setChecked(True)
            self._group.addButton(btn, i)
            row.addWidget(btn)
            btn.clicked.connect(lambda _=False, s=st: self._apply_state(s))
        layout.addLayout(row)

        layout.addWidget(QLabel("display_level（颜色强度）"))
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 100)
        self._slider.setValue(50)
        self._slider.valueChanged.connect(self._on_slider)
        layout.addWidget(self._slider)

        self._info = QLabel("")
        self._info.setWordWrap(True)
        layout.addWidget(self._info)

        row2 = QHBoxLayout()
        mute_btn = QPushButton("静音")
        mute_btn.setCheckable(True)
        mute_btn.toggled.connect(self._overlay.set_muted)
        demo_btn = QPushButton("Demo")
        demo_btn.setCheckable(True)
        demo_btn.toggled.connect(self._overlay.set_demo_mode)
        recal_btn = QPushButton("重新校准")
        recal_btn.clicked.connect(self._on_recalibrate)
        quit_btn = QPushButton("退出")
        quit_btn.clicked.connect(QApplication.quit)
        row2.addWidget(mute_btn)
        row2.addWidget(demo_btn)
        row2.addWidget(recal_btn)
        row2.addWidget(quit_btn)
        layout.addLayout(row2)

        layout.addWidget(
            QLabel(
                "提示: 可拖动浮窗位置；右键浮窗也有菜单。\n"
                "快捷键 1~4 / M / D / Esc"
            )
        )

        self._overlay.mute_changed.connect(mute_btn.setChecked)
        self._overlay.demo_mode_changed.connect(demo_btn.setChecked)
        self._overlay.recalibrate_requested.connect(self._on_recalibrate)
        self._overlay.quit_requested.connect(QApplication.quit)

        self._apply_state(OverlayState.NORMAL)
        self._refresh_info()

    def _on_slider(self, value: int) -> None:
        self._level = value / 100.0
        self._apply_current()

    def _apply_state(self, state: OverlayState) -> None:
        self._current_state = state
        self._apply_current()
        self._refresh_info()

    def _apply_current(self) -> None:
        self._overlay.set_state(self._current_state, self._level)

    def _refresh_info(self) -> None:
        self._info.setText(
            f"当前: {self._current_state.value}  level={self._level:.2f}\n"
            f"静音={self._overlay.is_muted()}  demo={self._overlay.is_demo_mode()}"
        )

    def _on_recalibrate(self) -> None:
        print("[Demo] 收到重新校准请求（正式版将重启 baseline）")
        self._refresh_info()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        mapping = {
            Qt.Key.Key_1: OverlayState.NO_FACE,
            Qt.Key.Key_2: OverlayState.NORMAL,
            Qt.Key.Key_3: OverlayState.MILD,
            Qt.Key.Key_4: OverlayState.SUSTAINED,
        }
        if key in mapping:
            idx = (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3, Qt.Key.Key_4).index(key)
            self._group.button(idx).setChecked(True)
            self._apply_state(mapping[key])
        elif key == Qt.Key.Key_Up:
            self._slider.setValue(min(100, self._slider.value() + 5))
        elif key == Qt.Key.Key_Down:
            self._slider.setValue(max(0, self._slider.value() - 5))
        elif key == Qt.Key.Key_M:
            self._overlay.set_muted(not self._overlay.is_muted())
        elif key == Qt.Key.Key_D:
            self._overlay.set_demo_mode(not self._overlay.is_demo_mode())
        elif key in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            QApplication.quit()
        else:
            super().keyPressEvent(event)
        self._refresh_info()


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("CalmDesk")

    overlay = CalmDeskOverlay()
    overlay.show_at_corner()

    panel = ControlPanel(overlay)
    panel.move(overlay.x() - panel.width() - 16, overlay.y())
    panel.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
