"""PyInstaller entry point; bypasses the source launcher entirely (DECISION-018)."""
from __future__ import annotations

import multiprocessing
import sys

# 冻结版里 torch/ultralytics 走 spawn 时会把 sys.executable（即 align.exe）当解释器
# 重新拉起子进程。没有这一步，`--multiprocessing-fork` 子进程会把整个应用再启动
# 一遍（第二个窗口 + 第二个实例写同一个用户数据目录），而不是执行 fork 目标。
# 必须放在任何 torch 导入（device_runtime / app_entry）之前。
multiprocessing.freeze_support()

# 必须在 app_entry（以及任何 torch 导入）之前挂载 GPU 运行时：
# 内置的是 CPU 版 torch，用户在「设置 → 运行设备」里装过 CUDA 版时走这里。
import device_runtime

device_runtime.activate()

from app_entry import run_app  # noqa: E402


if __name__ == "__main__":
    sys.exit(run_app())

