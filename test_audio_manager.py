#!/usr/bin/env python3
"""
CalmDesk AudioManager 简单测试

用法:
    python test_audio_manager.py
    python test_audio_manager.py --wav path/to/reminder.wav
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import time

from audio_manager import AudioManager, create_silent_wav, wav_duration_seconds

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(message)s",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="测试 CalmDesk AudioManager")
    p.add_argument(
        "--wav",
        type=str,
        default="",
        help="要播放的 wav 路径；默认使用临时生成的短静音文件",
    )
    return p.parse_args()


def test_missing_file(am: AudioManager) -> None:
    print("\n[1] 缺失文件（应警告，不崩溃）")
    ok = am.play_once(os.path.join("assets", "not_exist.wav"))
    print(f"    play_once 返回: {ok}")


def test_muted(am: AudioManager, wav_path: str) -> None:
    print("\n[2] 静音（不应播放）")
    am.set_muted(True)
    ok = am.play_once(wav_path)
    print(f"    muted play_once 返回: {ok} (期望 False)")
    am.set_muted(False)


def test_play_once(am: AudioManager, wav_path: str) -> None:
    print("\n[3] 正常播放一次")
    ok = am.play_once(wav_path)
    print(f"    play_once 返回: {ok}")
    if ok:
        try:
            dur = wav_duration_seconds(wav_path)
        except Exception:
            dur = 0.5
        wait = max(0.5, dur + 0.2)
        print(f"    等待 {wait:.1f}s ...")
        time.sleep(wait)


def test_no_overlap(am: AudioManager, wav_path: str) -> None:
    print("\n[4] 快速重复触发（应 stop 后重播，不叠音）")
    am.play_once(wav_path)
    time.sleep(0.05)
    am.play_once(wav_path)
    time.sleep(0.8)


def test_stop(am: AudioManager, wav_path: str) -> None:
    print("\n[5] 播放中 stop")
    am.play_once(wav_path)
    time.sleep(0.1)
    am.stop()
    print("    已调用 stop()")
    time.sleep(0.2)


def main() -> int:
    if sys.platform != "win32":
        print("此测试面向 Windows winsound；当前系统可能无法实际出声。")

    args = parse_args()
    if args.wav and os.path.isfile(args.wav):
        wav_path = os.path.abspath(args.wav)
    else:
        tmp = os.path.join(tempfile.gettempdir(), "calmdesk_test_tone.wav")
        wav_path = create_silent_wav(tmp, duration_sec=0.4)
        print(f"使用临时测试 wav: {wav_path}")

    am = AudioManager()
    test_missing_file(am)
    test_muted(am, wav_path)
    test_play_once(am, wav_path)
    test_no_overlap(am, wav_path)
    test_stop(am, wav_path)

    print("\n全部测试步骤完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
