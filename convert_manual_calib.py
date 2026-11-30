# -*- coding: utf-8 -*-
"""兼容入口：输入输出工具已迁移到 data/rc_autocalib_io.py。

原命令保持不变：
  python yololite/convert_manual_calib.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.rc_autocalib_io import _cli  # noqa: E402

if __name__ == "__main__":
    _cli()
