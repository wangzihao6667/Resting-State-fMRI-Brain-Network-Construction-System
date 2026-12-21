#!/usr/bin/env python
"""图形界面入口.

    python run_gui.py

若只想跑计算, 用 ``python run_pipeline.py``。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    try:
        from rsfmri_net import gui
    except Exception as exc:  # noqa: BLE001
        print("导入界面模块失败, 请检查依赖是否安装完整:")
        print(f"  {exc}")
        print("可执行: pip install -r requirements.txt")
        return 1
    gui.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
