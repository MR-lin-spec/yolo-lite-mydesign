# -*- coding: utf-8 -*-
"""兼容入口：RC-AutoCalib 二级子模块。

实现已按"注册-插入"规范迁入 ``yololite/nn/modules/rc_autocalib_submodules.py``，
并通过 ``yololite.nn.modules`` 统一导出。本文件保留原路径导入，方便旧脚本
（``from rc_autocalib_submodules import ...``）继续使用。
"""

from yololite.nn.modules.rc_autocalib_submodules import *  # noqa: F401,F403
from yololite.nn.modules.rc_autocalib_submodules import __all__  # noqa: F401
