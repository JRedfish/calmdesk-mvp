# CalmDesk MVP

Windows 本地桌面陪伴组件：摄像头实时检测皱眉，置顶浮窗反馈，累计紧张时 gentle 音频提醒。

**隐私**：所有计算在本机完成，不上传、不保存视频。

## 环境要求

- Windows 10/11
- Python 3.10
- 摄像头可用

## 安装

```powershell
cd d:\python\hackathon

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

若已有 `frowning_recognition\venv` 且依赖已装好，可直接激活该环境。

## 运行

```powershell
python main.py
```

可选参数：

```powershell
python main.py --camera 1      # 指定摄像头
python main.py --demo          # Demo 模式（更短阈值，便于演示）
python main.py --audio assets\reminder.wav
```

## 使用说明

1. 启动后出现右下角**置顶浮窗**（约 140×194，含调试区）。
2. 前 **3 秒** 为 baseline 校准：请**自然看向屏幕、放松眉部**。
3. 校准完成后：
   - 放松 → 浅绿色
   - 轻度皱眉 → 橙色过渡
   - 持续皱眉 → 呼吸动画 +「吸气 / 呼气」
   - 窗口内累计皱眉达到阈值 → 播放 `assets/reminder.wav`（首次运行会自动生成默认提示音）
4. **右键浮窗**：静音、Demo 模式、重新校准、退出。
5. **拖动浮窗** 可改变位置。

### 调试区（浮窗底部）

- `state`：状态机当前状态
- `score`：皱眉分数
- `accum`：统计窗口内累计皱眉秒数

## 模块结构

| 文件 | 作用 |
|------|------|
| `main.py` | 主程序入口 |
| `vision_worker.py` | QThread 摄像头 + Face Mesh + 皱眉检测 |
| `frown_detector.py` | 皱眉分数 |
| `state_machine.py` | 状态机 |
| `overlay_widget.py` | PySide6 浮窗 UI |
| `audio_manager.py` | winsound 播放 wav |

## 分步调试（可选）

```powershell
python debug_face_mesh.py
python test_frown_detector.py
python test_state_machine.py
python main_ui_demo.py
python test_audio_manager.py
```

## 常见问题

- **摄像头打不开**：关闭占用摄像头的应用；检查 Windows 设置 → 隐私 → 相机。
- **按 Q 无反应**（调试脚本）：先点击 OpenCV 窗口再按键。
- **无声音**：确认未开启静音；确认 `assets/reminder.wav` 存在或让程序自动生成。
- **mediapipe 无 `solutions`**：请使用 `mediapipe>=0.10.9,<0.11`，不要用 0.10.30+ 的 breaking 版本。

## Demo 模式阈值（参考）

| 参数 | Normal | Demo |
|------|--------|------|
| 轻度触发 | 3s | 1s |
| 持续紧绷 | 8s | 3s |
| 累计窗口 | 300s | 30s |
| 累计阈值 | 60s | 8s |
