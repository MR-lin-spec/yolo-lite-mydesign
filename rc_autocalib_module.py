# -*- coding: utf-8 -*-
"""兼容入口：RC-AutoCalib 顶层 5 模块 + 迭代闭环容器。

实现已按"注册-插入"规范迁入 ``yololite/nn/modules/rc_autocalib.py``，
装配入口为 ``yololite.nn.build_rc_autocalib_model()`` / ``build_rc_autocalib()``。
本文件保留原路径导入，方便旧脚本继续使用。
"""

from yololite.nn.modules.rc_autocalib import *  # noqa: F401,F403
from yololite.nn.modules.rc_autocalib import __all__  # noqa: F401
