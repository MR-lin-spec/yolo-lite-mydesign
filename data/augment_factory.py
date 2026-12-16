"""YAML 驱动的数据增强工厂与增强示例可视化。

支持在 YAML 中写：

```yaml
augment_ops:
  - Mosaic
  - name: RandomFlip
    kwargs: {direction: horizontal, p: 0.5}
```

未指定 ``augment_ops`` 时，训练流水线回退到原有 ``v8_transforms``。
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import cv2
import numpy as np

from yololite.data.augment import (
    Albumentations,
    ClassBalancedCutMix,
    Compose,
    CopyPaste,
    DataMoE,
    Format,
    LetterBox,
    MixUp,
    Mosaic,
    RandomFlip,
    RandomHSV,
    RandomPerspective,
    SelfCutMix,
)
from yololite.utils import DEFAULT_CFG, LOGGER

_ALIASES = {
    "letterbox": "LetterBox",
    "mosaic": "Mosaic",
    "randomperspective": "RandomPerspective",
    "perspective": "RandomPerspective",
    "randomhsv": "RandomHSV",
    "hsv": "RandomHSV",
    "randomflip": "RandomFlip",
    "flip": "RandomFlip",
    "mixup": "MixUp",
    "copypaste": "CopyPaste",
    "albumentations": "Albumentations",
    "selfcutmix": "SelfCutMix",
    "classbalancedcutmix": "ClassBalancedCutMix",
    "balancedcutmix": "ClassBalancedCutMix",
    "minorityboostcutmix": "ClassBalancedCutMix",
    "minorityboost": "ClassBalancedCutMix",
    "datamoe": "DataMoE",
    "data_moe": "DataMoE",
    "moe": "DataMoE",
}


def parse_op_spec(spec):
    """支持字符串或 {name, kwargs} 字典两种 YAML 写法。"""
    if isinstance(spec, str):
        name, kwargs = spec, {}
    elif isinstance(spec, dict):
        name = spec.get("name") or spec.get("op") or spec.get("type")
        kwargs = dict(spec.get("kwargs", {}))
        for key in (
            "p",
            "n",
            "direction",
            "mode",
            "hgain",
            "sgain",
            "vgain",
            "alpha",
            "target_ratio",
            "targets",
            "balance_alpha",
            "temperature",
        ):
            if key in spec:
                kwargs[key] = spec[key]
    else:
        raise TypeError(f"无法识别的增强配置: {spec!r}")

    if not name:
        raise ValueError(f"增强配置缺少 name: {spec!r}")
    name = _ALIASES.get(str(name).lower(), str(name))
    return name, kwargs


def _hyp_get(hyp, key, default=None):
    return getattr(hyp, key, default) if hyp is not None else default


def _resolve_kwargs(name, dataset, imgsz, hyp, stretch, user_kwargs, force_p):
    """合并 YAML 显式参数与默认超参，构造各类增强的 kwargs。"""
    kwargs = {}
    if name == "LetterBox":
        kwargs = dict(new_shape=(imgsz, imgsz), stride=32)
    elif name == "Mosaic":
        kwargs = dict(dataset=dataset, imgsz=imgsz, p=_hyp_get(hyp, "mosaic", 1.0), n=4)
    elif name == "RandomPerspective":
        kwargs = dict(
            degrees=_hyp_get(hyp, "degrees", 0.0),
            translate=_hyp_get(hyp, "translate", 0.1),
            scale=_hyp_get(hyp, "scale", 0.5),
            shear=_hyp_get(hyp, "shear", 0.0),
            perspective=_hyp_get(hyp, "perspective", 0.0),
            pre_transform=None if stretch else LetterBox(new_shape=(imgsz, imgsz)),
        )
    elif name == "RandomHSV":
        kwargs = dict(
            hgain=_hyp_get(hyp, "hsv_h", 0.015),
            sgain=_hyp_get(hyp, "hsv_s", 0.7),
            vgain=_hyp_get(hyp, "hsv_v", 0.4),
        )
    elif name == "RandomFlip":
        kwargs = dict(p=0.5, direction="horizontal", flip_idx=None)
    elif name == "SelfCutMix":
        kwargs = dict(
            hgain=_hyp_get(hyp, "hsv_h", 0.015),
            sgain=_hyp_get(hyp, "hsv_s", 0.7),
            vgain=_hyp_get(hyp, "hsv_v", 0.4),
            alpha=_hyp_get(hyp, "selfcutmix_alpha", 1.0),
            p=_hyp_get(hyp, "selfcutmix_p", 0.5),
        )
    elif name == "ClassBalancedCutMix":
        kwargs = dict(
            dataset=dataset,
            p=_hyp_get(hyp, "class_balanced_cutmix_p", 0.7),
            context_ratio=_hyp_get(hyp, "class_balanced_cutmix_context", 0.35),
            surplus_gamma=_hyp_get(hyp, "class_balanced_cutmix_gamma", 1.5),
            target_ratio=_hyp_get(hyp, "class_balanced_cutmix_target_ratio", 1.0),
            max_add=_hyp_get(hyp, "class_balanced_cutmix_max_add", 2),
            iou_thres=_hyp_get(hyp, "class_balanced_cutmix_iou_thres", 0.3),
            patch_overlap_thres=_hyp_get(hyp, "class_balanced_cutmix_patch_overlap", 0.02),
            hgain=_hyp_get(hyp, "hsv_h", 0.015),
            sgain=_hyp_get(hyp, "hsv_s", 0.7),
            vgain=_hyp_get(hyp, "hsv_v", 0.4),
        )
    elif name == "DataMoE":
        kwargs = dict(
            dataset=dataset,
            p=_hyp_get(hyp, "data_moe_p", 0.5),
            target_ratio=_hyp_get(hyp, "data_moe_target_ratio", 1.0),
            targets=_hyp_get(hyp, "data_moe_targets", None),
            balance_alpha=_hyp_get(hyp, "data_moe_balance_alpha", 1.0),
            temperature=_hyp_get(hyp, "data_moe_temperature", 1.0),
            expert_priors=_hyp_get(hyp, "data_moe_expert_priors", None),
        )
    elif name == "MixUp":
        kwargs = dict(dataset=dataset, p=_hyp_get(hyp, "mixup", 0.0))
    elif name == "CopyPaste":
        kwargs = dict(
            dataset=dataset,
            p=_hyp_get(hyp, "copy_paste", 0.0),
            mode=_hyp_get(hyp, "copy_paste_mode", "flip"),
        )
    elif name == "Albumentations":
        kwargs = dict(p=1.0)
    else:
        raise KeyError(f"未注册的数据增强操作: {name}")

    kwargs.update(user_kwargs)
    if force_p and "p" in kwargs:
        kwargs["p"] = 1.0  # 示例图必须真正执行该增强
    return kwargs


def create_augment_op(spec, dataset, imgsz, hyp, stretch=False, force_p=False):
    """按 YAML 配置创建一个增强操作实例。"""
    name, kwargs = parse_op_spec(spec)
    resolved = _resolve_kwargs(name, dataset, imgsz, hyp, stretch, kwargs, force_p)
    classes = {
        "LetterBox": LetterBox,
        "Mosaic": Mosaic,
        "RandomPerspective": RandomPerspective,
        "RandomHSV": RandomHSV,
        "RandomFlip": RandomFlip,
        "SelfCutMix": SelfCutMix,
        "ClassBalancedCutMix": ClassBalancedCutMix,
        "DataMoE": DataMoE,
        "MixUp": MixUp,
        "CopyPaste": CopyPaste,
        "Albumentations": Albumentations,
    }
    op = classes[name](**resolved)
    if force_p and hasattr(op, "p"):
        op.p = 1.0
    return name, op


def build_augment_ops(ops, dataset, imgsz, hyp, stretch=False):
    """把 YAML 中的增强列表构建成 Compose。"""
    transforms = []
    for spec in ops or []:
        _, op = create_augment_op(spec, dataset, imgsz, hyp, stretch, force_p=False)
        transforms.append(op)
    return Compose(transforms)


def visualize_augmentations(data_yaml, out_dir, ops, imgsz=640, per_op=1, seed=0):
    """为每个 YAML 指定的增强操作生成一张带框示例图，保存到 runs 目录。"""
    from yololite.data.dataset import YOLODataset
    from yololite.data.utils import check_det_dataset
    from yololite.utils.plotting import plot_images

    random.seed(seed)
    np.random.seed(seed)

    data = check_det_dataset(str(data_yaml))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = YOLODataset(
        img_path=data["train"],
        imgsz=imgsz,
        augment=False,
        data=data,
        hyp=DEFAULT_CFG,
        prefix="augment-viz: ",
    )
    valid_indices = [i for i, label in enumerate(base.labels) if len(label["cls"]) > 0]
    if not valid_indices:
        raise RuntimeError(f"训练集中没有可用标注图像: {data['train']}")
    # Mosaic / MixUp / CopyPaste / DataMoE 会从 dataset 中采样其它图像
    base.buffer = valid_indices
    base.max_buffer_length = len(valid_indices)

    manifest = []
    for op_idx, spec in enumerate(ops or []):
        name, op = create_augment_op(
            spec, dataset=base, imgsz=imgsz, hyp=DEFAULT_CFG, force_p=True
        )
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
        pipeline = Compose(
            [
                op,
                Format(bbox_format="xywh", normalize=True, batch_idx=True, bgr=0.0),
            ]
        )

        for sample_idx in range(per_op):
            source_idx = valid_indices[sample_idx % len(valid_indices)]
            label = base.get_image_and_label(source_idx)
            label["im_file"] = str(label["im_file"])
            out = pipeline(label)
            batch = YOLODataset.collate_fn([out])
            fname = out_dir / f"{op_idx:02d}_{safe_name}_{sample_idx:02d}.jpg"
            canvas = plot_images(
                images=batch["img"],
                batch_idx=batch["batch_idx"],
                cls=batch["cls"].squeeze(-1),
                bboxes=batch["bboxes"],
                paths=batch["im_file"],
                names=data.get("names"),
                save=False,
                threaded=False,
            )
            if canvas is not None:
                cv2.imwrite(str(fname), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            manifest.append(f"{name}: {fname}")

    with open(out_dir / "manifest.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(manifest) + "\n")
    LOGGER.info(f"增强示例图已保存到: {out_dir}")
