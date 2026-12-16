#!/usr/bin/env python3
"""YAML 驱动的 Lite-YOLO 训练测试入口。

修改 cfg/data/train_rdd.yaml 后直接运行：
    python main.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from yololite import YOLOLite
from yololite.data.augment_factory import visualize_augmentations
from yololite.nn.tasks import DetectionModel, torch_safe_load, yaml_model_load
from yololite.utils import LOGGER, format_duration, yaml_load
from yololite.utils.augment_stats import plot_augmented_class_stats
from yololite.utils.data_stats import plot_data_stats

CONFIG_PATH = ROOT / "cfg" / "data" / "train_rdd.yaml"
MODEL_PATH = ROOT / "cfg" / "Lite-YOLO-More.yaml"
STATS_KEYS = {"data_stats", "data_stats_out", "data_stats_split", "data_stats_per_class"}
VIZ_KEYS = {"augment_viz", "augment_viz_dir", "augment_viz_per_op"}
AUG_STATS_KEYS = {"augment_stats", "augment_stats_out", "augment_stats_samples"}


def resolve_path(value: str) -> Path:
    """相对路径按项目根目录解析。"""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def build_model(model_path: Path, weights_path: Path, data_path: Path) -> YOLOLite:
    """按最新 YAML 构建模型，并把增强权重按 key + shape 交集迁移进来。"""
    model_cfg = yaml_model_load(str(model_path))
    data_cfg = yaml_load(str(data_path))
    detection = DetectionModel(
        model_cfg,
        ch=model_cfg.get("ch", 3),
        nc=data_cfg.get("nc"),
        verbose=True,
    )

    ckpt, _ = torch_safe_load(str(weights_path))
    src = ckpt.get("ema") or ckpt.get("model")
    if src is None:
        raise KeyError(f"权重中缺少 'model' / 'ema': {weights_path}")
    detection.load({"model": src}, verbose=True)

    wrapper = YOLOLite(str(model_path), verbose=False)
    wrapper.model = detection
    wrapper.ckpt = ckpt
    wrapper.ckpt_path = str(weights_path)
    wrapper.overrides["model"] = str(model_path)
    return wrapper


def main(config_path: str | Path | None = None) -> None:
    run_start = time.time()
    cfg_path = Path(config_path).resolve() if config_path else CONFIG_PATH
    cfg = yaml_load(str(cfg_path))

    model_path = resolve_path(str(cfg.get("model") or MODEL_PATH))
    weights_path = resolve_path(cfg["weights"])
    data_path = resolve_path(cfg["data"])
    if not model_path.is_file():
        raise FileNotFoundError(f"模型配置不存在: {model_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"增强权重不存在: {weights_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"数据集配置不存在: {data_path}")

    train_kwargs = {
        k: v
        for k, v in cfg.items()
        if k not in ({"model", "weights", "data"} | STATS_KEYS | VIZ_KEYS | AUG_STATS_KEYS)
    }
    if train_kwargs.get("device") in (None, ""):
        train_kwargs.pop("device", None)
    if "project" in train_kwargs:
        train_kwargs["project"] = str(resolve_path(train_kwargs["project"]))

    LOGGER.info(f"[setup] config  : {cfg_path}")
    LOGGER.info(f"[setup] model   : {model_path}")
    LOGGER.info(f"[setup] weights : {weights_path}")
    LOGGER.info(f"[setup] data    : {data_path}")

    stats_out = None
    if cfg.get("data_stats", False):
        stats_out = resolve_path(str(cfg.get("data_stats_out", "runs/detect/data_stats")))
        LOGGER.info(f"[setup] stats   : {stats_out}")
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
        LOGGER.info(f"[setup] augment: {augment_viz_out}")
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
        LOGGER.info(f"[setup] augment stats: {augment_stats_out}")
        plot_augmented_class_stats(
            data_path,
            augment_stats_out,
            augment_ops,
            imgsz=int(cfg.get("imgsz", 640)),
            samples=int(cfg.get("augment_stats_samples", 200)),
        )

    model = build_model(model_path, weights_path, data_path)
    metrics = model.train(data=str(data_path), **train_kwargs)

    LOGGER.info("[done] 训练完成")
    if stats_out is not None:
        LOGGER.info(f"[done] 数据统计结果: {stats_out}")
    if augment_viz_out is not None:
        LOGGER.info(f"[done] 增强示例图: {augment_viz_out}")
    if augment_stats_out is not None:
        LOGGER.info(f"[done] 增强后类别统计: {augment_stats_out}")
    if metrics is not None:
        LOGGER.info(f"[done] metrics: {getattr(metrics, 'results_dict', metrics)}")
    project = resolve_path(str(cfg.get("project", "runs/detect")))
    LOGGER.info(f"[done] 权重与日志目录: {project / str(cfg.get('name', 'train'))}")
    LOGGER.info(f"[done] 总运行时间: {format_duration(time.time() - run_start)}")


if __name__ == "__main__":
    main()
