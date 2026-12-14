#!/usr/bin/env python3
"""YAML 驱动的 Lite-YOLO 训练测试入口。

修改 cfg/data/train_rdd.yaml 后直接运行：
    python main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from yololite import YOLOLite
from yololite.data.augment_factory import visualize_augmentations
from yololite.utils import yaml_load
from yololite.utils.augment_stats import plot_augmented_class_stats
from yololite.utils.data_stats import plot_data_stats

CONFIG_PATH = ROOT / "cfg" / "data" / "train_rdd.yaml"
STATS_KEYS = {"data_stats", "data_stats_out", "data_stats_split", "data_stats_per_class"}
VIZ_KEYS = {"augment_viz", "augment_viz_dir", "augment_viz_per_op"}
AUG_STATS_KEYS = {"augment_stats", "augment_stats_out", "augment_stats_samples"}


def resolve_path(value: str) -> Path:
    """相对路径按项目根目录解析。"""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def main() -> None:
    cfg = yaml_load(str(CONFIG_PATH))

    weights_path = resolve_path(cfg["weights"])
    data_path = resolve_path(cfg["data"])
    if not weights_path.is_file():
        raise FileNotFoundError(f"预训练权重不存在: {weights_path}\n请先运行 transform_weights.py")
    if not data_path.is_file():
        raise FileNotFoundError(f"数据集配置不存在: {data_path}")

    train_kwargs = {
        k: v
        for k, v in cfg.items()
        if k not in ({"weights", "data"} | STATS_KEYS | VIZ_KEYS | AUG_STATS_KEYS)
    }
    if train_kwargs.get("device") in (None, ""):
        train_kwargs.pop("device", None)
    if "project" in train_kwargs:
        train_kwargs["project"] = str(resolve_path(train_kwargs["project"]))

    print(f"[setup] config  : {CONFIG_PATH}")
    print(f"[setup] weights : {weights_path}")
    print(f"[setup] data    : {data_path}")

    stats_out = None
    if cfg.get("data_stats", False):
        stats_out = resolve_path(str(cfg.get("data_stats_out", "runs/detect/data_stats")))
        print(f"[setup] stats   : {stats_out}")
        plot_data_stats(
            data_path,
            stats_out,
            split=str(cfg.get("data_stats_split", "train")),
            per_class=int(cfg.get("data_stats_per_class", 1)),
        )

    augment_ops = cfg.get("augment_ops") or []
    augment_viz_out = None
    if cfg.get("augment_viz", False) and augment_ops:
        augment_viz_out = resolve_path(str(cfg.get("augment_viz_dir", "runs/detect/augment")))
        print(f"[setup] augment: {augment_viz_out}")
        visualize_augmentations(
            data_path,
            augment_viz_out,
            augment_ops,
            imgsz=int(cfg.get("imgsz", 640)),
            per_op=int(cfg.get("augment_viz_per_op", 1)),
        )

    augment_stats_out = None
    if cfg.get("augment_stats", False) and augment_ops:
        augment_stats_out = resolve_path(
            str(cfg.get("augment_stats_out", "runs/detect/augment_stats"))
        )
        print(f"[setup] augment stats: {augment_stats_out}")
        plot_augmented_class_stats(
            data_path,
            augment_stats_out,
            augment_ops,
            imgsz=int(cfg.get("imgsz", 640)),
            samples=int(cfg.get("augment_stats_samples", 200)),
        )

    model = YOLOLite(str(weights_path), verbose=True)
    metrics = model.train(data=str(data_path), **train_kwargs)

    print("[done] 训练完成")
    if stats_out is not None:
        print(f"[done] 数据统计结果: {stats_out}")
    if augment_viz_out is not None:
        print(f"[done] 增强示例图: {augment_viz_out}")
    if augment_stats_out is not None:
        print(f"[done] 增强后类别统计: {augment_stats_out}")
    if metrics is not None:
        print("[done] metrics:", getattr(metrics, "results_dict", metrics))
    project = resolve_path(str(cfg.get("project", "runs/detect")))
    print(f"[done] 权重与日志目录: {project / str(cfg.get('name', 'train'))}")


if __name__ == "__main__":
    main()
