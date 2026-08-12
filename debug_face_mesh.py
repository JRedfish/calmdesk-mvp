"""
CalmDesk - Face Mesh 调试程序（第 1 步）

用法:
    python debug_face_mesh.py
    python debug_face_mesh.py --camera 1

按 q 或 Esc 退出（请先点击视频窗口，确保其获得焦点）。
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import mediapipe as mp
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CalmDesk Face Mesh 调试")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="摄像头设备索引，默认 0",
    )
    return parser.parse_args()


def open_camera(index: int) -> cv2.VideoCapture:
    """打开摄像头；失败时打印友好提示并退出。"""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        print()
        print("  无法打开摄像头")
        print(f"  尝试的设备索引: {index}")
        print()
        print("  请检查:")
        print("    1. 摄像头是否已连接并被 Windows 识别")
        print("    2. 是否有其他程序占用摄像头（Teams、Zoom、相机应用等）")
        print("    3. 系统设置 -> 隐私 -> 相机 是否允许桌面应用访问")
        print("    4. 若有多颗摄像头，可尝试: python debug_face_mesh.py --camera 1")
        print()
        sys.exit(1)

    # 预热：部分设备首帧会失败
    for _ in range(10):
        ok, _ = cap.read()
        if ok:
            break
        time.sleep(0.05)
    else:
        cap.release()
        print()
        print("  摄像头已打开，但无法读取画面。")
        print("  请关闭占用摄像头的程序后重试。")
        print()
        sys.exit(1)

    return cap


def draw_overlay(
    frame: np.ndarray,
    face_detected: bool,
    fps: float,
) -> None:
    """在左上角绘制状态文字。"""
    status = "Face: YES" if face_detected else "Face: NO"
    color = (0, 200, 0) if face_detected else (0, 0, 255)

    cv2.putText(
        frame,
        status,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Click window, then Q / Esc to quit",
        (10, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    cap = open_camera(args.camera)

    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    # 单张人脸， refine 开启可获得虹膜等更细关键点
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    window_name = "CalmDesk - Face Mesh Debug"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    prev_time = time.perf_counter()
    fps = 0.0

    print("Face Mesh 调试已启动。")
    print("退出: 先点击视频窗口，再按 Q 或 Esc（终端里按 Q 无效）。")

    def should_quit() -> bool:
        # waitKey 必须配合 imshow 的窗口；略长一点的等待有利于 Windows 收键
        key = cv2.waitKey(10) & 0xFF
        return key in (ord("q"), ord("Q"), 27)

    try:
        while True:
            if should_quit():
                break

            ok, frame = cap.read()
            if not ok:
                print("警告: 读取帧失败，跳过...")
                # 仍刷新窗口并轮询按键，否则读帧失败时按 Q 永远无法退出
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(
                    blank,
                    "Camera read failed - press Q or Esc",
                    (20, 240),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
                cv2.imshow(window_name, blank)
                if should_quit():
                    break
                continue

            # MediaPipe 使用 RGB
            frame = cv2.flip(frame, 1)  # 镜像，更符合自拍习惯
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            face_detected = bool(results.multi_face_landmarks)

            if face_detected:
                for landmarks in results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style(),
                    )
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=landmarks,
                        connections=mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style(),
                    )
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=landmarks,
                        connections=mp_face_mesh.FACEMESH_IRISES,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style(),
                    )

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

            draw_overlay(frame, face_detected, fps)
            cv2.imshow(window_name, frame)

            if should_quit():
                break
    finally:
        face_mesh.close()
        cap.release()
        cv2.destroyWindow(window_name)
        cv2.waitKey(1)
        print("已退出。")


if __name__ == "__main__":
    main()
