#!/usr/bin/env python3
"""
CalmDesk 状态机 - 命令行模拟测试

用法:
    python test_state_machine.py              # 运行内置场景
    python test_state_machine.py --demo       # 使用 demo 模式参数
    python test_state_machine.py --interactive  # 逐步手动输入

内置场景覆盖:
  NO_FACE -> NORMAL -> MILD -> SUSTAINED -> 累计提醒 -> RECOVERY -> NORMAL
"""

from __future__ import annotations

import argparse
import time
from typing import Iterable, List, Tuple

from state_machine import (
    DEMO_MODE_CONFIG,
    NORMAL_MODE_CONFIG,
    CalmDeskState,
    CalmDeskStateMachine,
    StateMachineOutput,
)


# (duration_sec, face_present, is_frowning, frown_score, label)
Step = Tuple[float, bool, bool, float, str]


def run_scenario(
    name: str,
    steps: Iterable[Step],
    *,
    demo_mode: bool = False,
    verbose: bool = True,
) -> List[StateMachineOutput]:
    sm = CalmDeskStateMachine(demo_mode=demo_mode)
    t0 = time.monotonic()
    now = t0
    outputs: List[StateMachineOutput] = []

    if verbose:
        mode = "DEMO" if demo_mode else "NORMAL"
        cfg = DEMO_MODE_CONFIG if demo_mode else NORMAL_MODE_CONFIG
        print()
        print("=" * 72)
        print(f"场景: {name}  [{mode}]")
        print(
            f"  mild={cfg.mild_trigger_seconds}s  sustained={cfg.sustained_trigger_seconds}s  "
            f"recovery={cfg.recovery_seconds}s"
        )
        print(
            f"  window={cfg.accumulation_window_seconds}s  "
            f"accum_threshold={cfg.accumulation_threshold_seconds}s"
        )
        print("-" * 72)
        print(
            f"{'t(s)':>6}  {'state':<22}  {'audio':^5}  {'breath':^6}  "
            f"{'level':>5}  {'frown_t':>7}  {'relax_t':>7}  {'win_t':>6}  note"
        )

    for duration, face, frowning, score, label in steps:
        # 每 0.1s 仿真一帧，保证计时准确
        tick = 0.1
        elapsed = 0.0
        while elapsed < duration - 1e-9:
            step = min(tick, duration - elapsed)
            now += step
            elapsed += step
            out = sm.update(
                face_present=face,
                is_frowning=frowning,
                frown_score=score,
                current_time=now,
            )
            outputs.append(out)

            if verbose and _should_print(out, outputs):
                _print_row(now - t0, out, label if elapsed + step >= duration - 1e-9 else "")

    if verbose:
        print("=" * 72)
    return outputs


def _should_print(out: StateMachineOutput, outputs: List[StateMachineOutput]) -> bool:
    if len(outputs) <= 1:
        return True
    prev = outputs[-2]
    return (
        out.current_state != prev.current_state
        or out.should_play_audio
        or abs(out.display_level - prev.display_level) > 0.15
    )


def _print_row(t: float, out: StateMachineOutput, note: str) -> None:
    audio = "YES" if out.should_play_audio else "-"
    breath = "on" if out.breathing_active else "-"
    print(
        f"{t:6.1f}  {out.current_state.value:<22}  {audio:^5}  {breath:^6}  "
        f"{out.display_level:5.2f}  {out.continuous_frown_seconds:7.1f}  "
        f"{out.continuous_relax_seconds:7.1f}  {out.window_frown_seconds:6.1f}  {note}"
    )


def scenario_full_flow_demo() -> List[Step]:
    """Demo 模式：较快走完完整流转。"""
    return [
        (1.0, False, False, 0.0, "无人脸"),
        (2.0, True, False, 0.05, "人脸出现，放松"),
        (1.5, True, True, 0.55, "开始皱眉 -> MILD"),
        (2.0, True, True, 0.75, "持续皱眉 -> SUSTAINED"),
        (6.0, True, True, 0.85, "窗口内累计皱眉 -> 音频提醒"),
        (2.0, True, True, 0.8, "仍在皱眉，不应重复音频"),
        (2.0, True, False, 0.1, "放松 -> RECOVERY"),
        (1.5, True, False, 0.05, "恢复完成 -> NORMAL"),
        (3.0, True, True, 0.7, "再次皱眉，新周期可再提醒"),
        (10.0, True, True, 0.8, "累计足够再次触发"),
    ]


def scenario_recovery_interrupt() -> List[Step]:
    """恢复未完成时再次皱眉。"""
    return [
        (1.0, True, False, 0.0, "NORMAL"),
        (2.0, True, True, 0.6, "-> MILD"),
        (4.0, True, True, 0.8, "-> SUSTAINED"),
        (1.0, True, False, 0.1, "-> RECOVERY"),
        (0.5, True, True, 0.65, "恢复中再次皱眉 -> MILD"),
        (2.0, True, False, 0.05, "再放松"),
        (2.0, True, False, 0.0, "-> NORMAL"),
    ]


def scenario_normal_mode_mild_only() -> List[Step]:
    """正常模式：短暂皱眉后恢复，不触发持续紧张。"""
    return [
        (1.0, True, False, 0.0, "NORMAL"),
        (2.0, True, True, 0.5, "皱眉不足 3s"),
        (1.0, True, False, 0.0, "恢复"),
    ]


def run_interactive(demo_mode: bool) -> None:
    sm = CalmDeskStateMachine(demo_mode=demo_mode)
    clock = 0.0
    print("交互模式。输入: <秒> <face0/1> <frown0/1> <score> [备注]  或 q 退出")
    print("示例: 1.0 1 1 0.7  开始皱眉")
    while True:
        try:
            line = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line or line.lower() in ("q", "quit", "exit"):
            break
        parts = line.split()
        if len(parts) < 4:
            print("需要 4 个字段: 秒 face frown score")
            continue
        duration = float(parts[0])
        face = parts[1] in ("1", "true", "yes")
        frowning = parts[2] in ("1", "true", "yes")
        score = float(parts[3])
        note = " ".join(parts[4:]) if len(parts) > 4 else ""
        tick = 0.1
        elapsed = 0.0
        out = None
        while elapsed < duration - 1e-9:
            step = min(tick, duration - elapsed)
            clock += step
            elapsed += step
            out = sm.update(
                face_present=face,
                is_frowning=frowning,
                frown_score=score,
                current_time=clock,
            )
        if out is not None:
            _print_row(clock, out, note)


def main() -> None:
    parser = argparse.ArgumentParser(description="CalmDesk state machine simulator")
    parser.add_argument("--demo", action="store_true", help="使用 demo 模式参数")
    parser.add_argument("--interactive", action="store_true", help="交互式逐步输入")
    parser.add_argument("--quiet", action="store_true", help="减少输出")
    args = parser.parse_args()

    if args.interactive:
        run_interactive(demo_mode=args.demo)
        return

    verbose = not args.quiet
    run_scenario(
        "完整流转 (demo 模式)",
        scenario_full_flow_demo(),
        demo_mode=True,
        verbose=verbose,
    )
    run_scenario("恢复中断", scenario_recovery_interrupt(), demo_mode=True, verbose=verbose)
    run_scenario("正常模式短暂皱眉", scenario_normal_mode_mild_only(), demo_mode=False, verbose=verbose)

    # 断言 demo 完整流转中曾触发音频
    outs = run_scenario("_assert", scenario_full_flow_demo(), demo_mode=True, verbose=False)
    audio_hits = [o for o in outs if o.should_play_audio]
    assert len(audio_hits) >= 1, "应至少触发一次音频"
    sustained = [o for o in outs if o.current_state == CalmDeskState.SUSTAINED_TENSION]
    assert len(sustained) >= 1, "应进入 SUSTAINED_TENSION"
    print()
    print("所有内置断言通过。")


if __name__ == "__main__":
    main()
