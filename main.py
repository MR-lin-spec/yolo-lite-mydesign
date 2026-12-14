#!/usr/bin/env python3
"""用 Lite-YOLO 预训练权重在 RDD2022China_Drone 上做小规模训练测试。

默认配置（可用命令行覆盖）：
- 权重: weights/Lite-YOLO-n.pt（由 transform_weights.py 导出）
- 数据: /media/yflzh/sda33/my_dataset/RDD2022China_Drone/data.yaml
- 训练: 1 epoch / batch 4 / imgsz 320 / workers 0

示例：
    python main.py
    python main.py --epochs 3 --batch 8 --imgsz 640 --device 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from yololite import YOLOLite

DEFAULT_DATA = Path("/media/yflzh/sda33/my_dataset/RDD2022China_Drone/data.yaml")
DEFAULT_WEIGHTS = ROOT / "weights" / "Lite-YOLO-n.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="Lite-YOLO 预训练权重训练测试")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Lite-YOLO 预训练权重路径")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="数据集 data.yaml 路径")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch", type=int, default=4, help="batch size")
    parser.add_argument("--imgsz", type=int, default=320, help="输入尺寸")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker 数")
    parser.add_argument("--device", default="", help="训练设备，如 0 / cpu；留空自动选择")
    parser.add_argument("--lr0", type=float, default=0.01, help="初始学习率")
    parser.add_argument("--project", default=str(ROOT / "runs" / "detect"), help="结果保存根目录")
    parser.add_argument("--name", default="litepretrain_rdd_test", help="实验名")
    parser.add_argument("--plots", action="store_true", help="保存训练/验证曲线图")
    parser.add_argument("--no-val", dest="val", action="store_false", help="训练后不做验证")
    parser.add_argument("--no-exist-ok", dest="exist_ok", action="store_false", help="不复用同名实验目录")
    parser.set_defaults(val=True, exist_ok=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights).expanduser().resolve()
    data_path = Path(args.data).expanduser().resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"预训练权重不存在: {weights_path}\n请先运行 transform_weights.py")
    if not data_path.is_file():
        raise FileNotFoundError(f"数据集配置不存在: {data_path}")

    print(f"[setup] weights : {weights_path}")
    print(f"[setup] data    : {data_path}")
    print(f"[setup] epochs  : {args.epochs}, batch={args.batch}, imgsz={args.imgsz}")

    model = YOLOLite(str(weights_path), verbose=True)

    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "workers": args.workers,
        "lr0": args.lr0,
        "project": args.project,
        "name": args.name,
        "exist_ok": args.exist_ok,
        "val": args.val,
        "plots": args.plots,
    }
    if args.device:
        train_kwargs["device"] = args.device

    metrics = model.train(**train_kwargs)

    print("[done] 训练完成")
    if metrics is not None:
        print("[done] metrics:", getattr(metrics, "results_dict", metrics))
    print(f"[done] 权重与日志目录: {Path(args.project).resolve() / args.name}")


if __name__ == "__main__":
    main()
