"""
CalmDesk - 皱眉检测 Demo

用法:
    python test_frown_detector.py
    python test_frown_detector.py --camera 1 --baseline 3

流程:
  1. 启动后 3 秒 baseline（请自然看向屏幕、放松眉部）
  2. 之后实时显示 frown_score / is_frowning
  3. 点击视频窗口后按 Q 或 Esc 退出
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

from frown_detector import BaselineState, FrownDetector, FrownDetectorConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CalmDesk frown detector demo")
    p.add_argument("--camera", type=int, default=0, help="摄像头索引")
    p.add_argument("--baseline", type=float, default=3.0, help="baseline 校准秒数")
    p.add_argument("--threshold", type=float, default=0.42, help="皱眉判定阈值")
    return p.parse_args()


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print()
        print("  无法打开摄像头")
        print(f"  设备索引: {index}")
        print("  请检查摄像头连接、占用情况及 Windows 隐私设置。")
        print()
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def should_quit() -> bool:
    key = cv2.waitKey(10) & 0xFF
    return key in (ord("q"), ord("Q"), 27)


def draw_text_block(frame: np.ndarray, lines: list[str], origin_y: int = 28) -> None:
    y = origin_y
    for i, line in enumerate(lines):
        color = (0, 255, 0) if i == 0 and "FROWNING" in line else (255, 255, 255)
        if "YES" in line and "Frowning" in line:
            color = (0, 140, 255)
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 if i > 0 else 0.65,
            color,
            2 if i < 2 else 1,
            cv2.LINE_AA,
        )
        y += 26 if i < 2 else 22


def main() -> None:
    args = parse_args()
    cap = open_camera(args.camera)

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    config = FrownDetectorConfig(
        baseline_seconds=args.baseline,
        frown_threshold=args.threshold,
    )
    detector = FrownDetector(config)
    detector.start_calibration()

    window = "CalmDesk - Frown Detector Demo"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    prev_t = time.perf_counter()
    fps = 0.0

    print("皱眉检测 Demo 已启动。")
    print(f"前 {args.baseline:.0f} 秒请自然看向屏幕、保持放松，用于 baseline。")
    print("退出: 点击视频窗口，按 Q 或 Esc。")

    try:
        while True:
            if should_quit():
                break

            ok, frame = cap.read()
            if not ok:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(
                    blank,
                    "Camera read failed - Q/Esc quit",
                    (30, 240),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
                cv2.imshow(window, blank)
                if should_quit():
                    break
                continue

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            landmarks = None
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

            result = detector.update(landmarks, w, h)
            dbg = result.debug_info

            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

            lines: list[str] = [f"FPS: {fps:.1f}"]

            state = dbg.get("baseline_state", "pending")
            if state == BaselineState.CALIBRATING.value:
                remain = detector.calibration_remaining()
                prog = dbg.get("calibration_progress", 0.0)
                lines.append(f"Baseline: calibrating ({remain:.1f}s left)")
                lines.append(f"Progress: {prog * 100:.0f}%  |  relax face")
                lines.append("Look at screen naturally")
            elif state == BaselineState.READY.value:
                lines.append(f"Baseline: READY")
                lines.append(f"Score: {result.frown_score:.3f}")
                frown_txt = "YES" if result.is_frowning else "no"
                lines.append(f"Frowning: {frown_txt}")
                if dbg.get("current") and dbg.get("baseline"):
                    cur = dbg["current"]
                    base = dbg["baseline"]
                    lines.append(
                        f"brow_dist cur/base: {cur['brow_inner_dist']:.3f}/{base['brow_inner_dist']:.3f}"
                    )
            else:
                lines.append("Baseline: pending (no face?)")

            if not dbg.get("face_ok", False) and state != BaselineState.CALIBRATING.value:
                lines.append("Face: NO")
            elif dbg.get("face_ok"):
                lines.append("Face: YES")

            lines.append("Click window, Q/Esc quit")
            draw_text_block(frame, lines)

            # 校准进度条
            if state == BaselineState.CALIBRATING.value:
                prog = detector.calibration_progress()
                bar_w = int((w - 40) * prog)
                cv2.rectangle(frame, (20, h - 30), (20 + bar_w, h - 12), (0, 200, 0), -1)
                cv2.rectangle(frame, (20, h - 30), (w - 20, h - 12), (180, 180, 180), 1)

            cv2.imshow(window, frame)
            if should_quit():
                break
    finally:
        face_mesh.close()
        cap.release()
        cv2.destroyWindow(window)
        cv2.waitKey(1)
        print("已退出。")


if __name__ == "__main__":
    main()
