#!/usr/bin/env python3
"""把 weights/ 中的 YOLO26 预训练权重迁移到 Lite-YOLO，并导出可直接加载的 .pt。

复用的项目内能力：
- ``torch_safe_load``：安全读取 YOLO 检查点
- ``yaml_model_load`` / ``DetectionModel``：按 YAML 构建 Lite-YOLO
- ``BaseModel.load``（即 ``DetectionModel.load``）：按 key + shape 交集迁移权重
- ``YOLOLite``：导出后回读验证
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from yololite import YOLOLite
from yololite.nn.tasks import DetectionModel, torch_safe_load, yaml_model_load
from yololite.utils import DEFAULT_CFG_DICT, DEFAULT_CFG_KEYS, LOGGER
from yololite.utils.torch_utils import intersect_dicts

SCALES = tuple("nsm lx".replace(" ", ""))


def infer_scale(weight_path: Path, fallback: str | None) -> str:
    """从权重文件名推断 n/s/m/l/x，失败时使用 YAML 中的 scale。"""
    stem = weight_path.stem
    match = re.search(r"yolo(?:v)?\d+([nsmxl])", stem, re.IGNORECASE)
    if not match:
        match = re.search(r"[-_]([nsmxl])$", stem, re.IGNORECASE)
    return match.group(1).lower() if match else (fallback or "n")


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO26 -> Lite-YOLO 权重迁移与导出")
    parser.add_argument(
        "--weights",
        default=str(ROOT / "weights" / "yolo26n.pt"),
        help="源 YOLO26 预训练权重路径",
    )
    parser.add_argument(
        "--yaml",
        default=str(ROOT / "cfg" / "Lite-YOLO.yaml"),
        help="Lite-YOLO 结构配置路径",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="导出的 Lite-YOLO 权重路径，默认 weights/Lite-YOLO-<scale>.pt",
    )
    parser.add_argument(
        "--scale",
        choices=SCALES,
        default=None,
        help="显式指定复合缩放；默认从源权重文件名推断",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="写入 train_args 的输入尺寸")
    parser.add_argument("--half", action="store_true", help="导出 FP16 权重，默认 FP32")
    parser.add_argument("--no-verify", dest="verify", action="store_false", help="跳过导出后回读验证")
    parser.set_defaults(verify=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights).expanduser().resolve()
    yaml_path = Path(args.yaml).expanduser().resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"源权重不存在: {weights_path}")
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Lite-YOLO 配置不存在: {yaml_path}")

    # 1) 构建目标 Lite-YOLO：复用 yaml_model_load + DetectionModel，不改变既有类实现
    cfg = yaml_model_load(str(yaml_path))
    scale = args.scale or infer_scale(weights_path, cfg.get("scale"))
    if scale not in cfg["scales"]:
        raise ValueError(f"scale={scale!r} 不在 YAML 的 scales 中: {tuple(cfg['scales'])}")
    cfg["scale"] = scale
    cfg["yaml_file"] = str(yaml_path)

    LOGGER.info(f"构建 Lite-YOLO: {yaml_path}, scale={scale}")
    model = DetectionModel(cfg, ch=cfg.get("ch", 3), verbose=True)

    # 与官方检查点字段对齐，便于后续加载 / 验证 / 训练
    model.nc = cfg["nc"]
    model.task = "detect"
    model.args = {
        **DEFAULT_CFG_DICT,
        "model": str(yaml_path),
        "task": "detect",
        "imgsz": args.imgsz,
    }

    # 2) 导入 YOLO26 预训练权重，调用继承而来的 model.load 做交集迁移
    src_ckpt, _ = torch_safe_load(str(weights_path))
    src_model = src_ckpt.get("ema") or src_ckpt.get("model")
    if src_model is None:
        raise KeyError(f"权重中缺少 'model' / 'ema': {weights_path}")

    src_state = src_model.float().state_dict()
    target_state = model.state_dict()  # 与 BaseModel.load 一致，key 带模块路径前缀
    main_keys = {k for k in target_state if not k.startswith("unlabeled_head.")}
    transferred = intersect_dicts(src_state, target_state)
    main_count = len(model.model.state_dict())  # 与 BaseModel.load 的日志分母一致
    LOGGER.info(f"从 {weights_path.name} 迁移 {len(transferred)}/{main_count} 个张量")
    model.load({"model": src_model}, verbose=True)

    skipped = sorted(main_keys - set(transferred))
    if skipped:
        LOGGER.info(f"{len(skipped)} 个新模块张量保持随机初始化，例如: {skipped[:3]}")

    # 3) 导出新的预训练权重
    out_path = (
        Path(args.out).expanduser().resolve()
        if args.out
        else weights_path.parent / f"Lite-YOLO-{scale}.pt"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_model = model.half() if args.half else model
    train_args = {k: v for k, v in model.args.items() if k in DEFAULT_CFG_KEYS}
    train_args["model"] = str(yaml_path)

    out_ckpt = {
        "epoch": -1,
        "best_fitness": None,
        "model": export_model,
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": train_args,
        "train_metrics": {},
        "train_results": {},
        "date": datetime.now().isoformat(),
        "source_weights": str(weights_path),
        "yaml_file": str(yaml_path),
        "scale": scale,
        "transferred_keys": len(transferred),
        "total_keys": main_count,
    }
    torch.save(out_ckpt, out_path)
    LOGGER.info(f"已导出 Lite-YOLO 预训练权重: {out_path}")

    # 4) 回读验证：确认 YOLOLite 可直接用新权重初始化
    if args.verify:
        loaded = YOLOLite(str(out_path), verbose=False)
        params = sum(p.numel() for p in loaded.model.parameters())
        probe = min(args.imgsz, 256)
        preds = loaded.model.predict(torch.zeros(1, cfg.get("ch", 3), probe, probe))
        keys = sorted(preds.keys()) if isinstance(preds, dict) else ["tensor"]
        LOGGER.info(
            f"验证通过: YOLOLite('{out_path.name}') 加载成功，"
            f"params={params:,}，forward keys={keys}"
        )

    LOGGER.info("完成。")


if __name__ == "__main__":
    main()
