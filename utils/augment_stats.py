"""增强前后类别数量对比绘图模块。

对同一批源图像统计两类结果：
- before：原始标注中的类别数量
- after：按 YAML 中全部增强操作组成的完整流水线执行后的类别数量

每个类别只绘制两根柱：增强前 / 增强后。
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from yololite.data.augment import Compose, Format
from yololite.data.augment_factory import create_augment_op
from yololite.data.dataset import YOLODataset
from yololite.data.utils import check_det_dataset
from yololite.utils import DEFAULT_CFG, LOGGER


def _class_names(data):
    names = data["names"]
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def _count_classes(class_ids, nc):
    cls = np.asarray(class_ids).reshape(-1).astype(np.int64)
    cls = cls[(cls >= 0) & (cls < nc)]
    return np.bincount(cls, minlength=nc)


def _plot_before_after(names, before, after, out_path, samples):
    nc = len(names)
    x = np.arange(nc)
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(10, nc * 1.6), 6))
    bars_before = ax.bar(x - width / 2, before, width, label="Before")
    bars_after = ax.bar(x + width / 2, after, width, label="After")

    ax.bar_label(bars_before, padding=3, fontsize=9)
    ax.bar_label(bars_after, padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}: {names[i]}" for i in range(nc)], rotation=25, ha="right")
    ax.set_ylabel("Instances")
    ax.set_title(f"Class counts before vs after augmentation (images={samples})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_augmented_class_stats(data_yaml, out_dir, ops, imgsz=640, samples=0, seed=0):
    """统计并绘制增强前后每个类别的数量对比。

    Args:
        data_yaml: 数据集 data.yaml 路径。
        out_dir: 输出目录（建议放在 runs 下）。
        ops: YAML 中的 augment_ops 列表。
        imgsz: 增强输入尺寸。
        samples: 参与统计的图像数；<=0 表示使用全部有效标注图像。
        seed: 随机种子，保证多次统计可比。
    """
    random.seed(seed)
    np.random.seed(seed)

    data = check_det_dataset(str(data_yaml))
    names = _class_names(data)
    nc = int(data["nc"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = YOLODataset(
        img_path=data["train"],
        imgsz=imgsz,
        augment=False,
        data=data,
        hyp=DEFAULT_CFG,
        prefix="augment-stats: ",
    )
    valid_indices = [i for i, label in enumerate(base.labels) if len(label["cls"]) > 0]
    if not valid_indices:
        raise RuntimeError(f"训练集中没有可用标注图像: {data['train']}")
    if samples <= 0 or samples > len(valid_indices):
        samples = len(valid_indices)
    selected = valid_indices[:samples]

    # Mosaic / MixUp / CopyPaste 会从 dataset.buffer 采样其它图像
    base.buffer = valid_indices
    base.max_buffer_length = len(valid_indices)

    before = np.zeros(nc, dtype=np.int64)
    after = np.zeros(nc, dtype=np.int64)
    for idx in selected:
        before += _count_classes(base.labels[idx]["cls"], nc)

    # 按 YAML 顺序构造完整增强流水线，末端 Format 输出归一化 xywh + cls
    augment_ops = [
        create_augment_op(spec, dataset=base, imgsz=imgsz, hyp=DEFAULT_CFG, force_p=False)[1]
        for spec in (ops or [])
    ]
    pipeline = Compose(
        [*augment_ops, Format(bbox_format="xywh", normalize=True, batch_idx=True, bgr=0.0)]
    )

    for idx in selected:
        label = base.get_image_and_label(idx)
        label["im_file"] = str(label["im_file"])
        out = pipeline(label)
        after += _count_classes(out["cls"], nc)

    _plot_before_after(
        names, before, after, out_dir / "augmented_class_counts.png", len(selected)
    )

    with open(out_dir / "augmented_class_counts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "name", "before", "after", "delta"])
        for cls in range(nc):
            writer.writerow(
                [cls, names[cls], int(before[cls]), int(after[cls]), int(after[cls] - before[cls])]
            )

    with open(out_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"samples: {len(selected)}\n")
        f.write(f"before_total: {int(before.sum())}\n")
        f.write(f"after_total: {int(after.sum())}\n")
        f.write(f"delta_total: {int(after.sum() - before.sum())}\n")

    LOGGER.info(f"增强前后类别统计完成: {out_dir}")
    return {"before": before, "after": after, "samples": len(selected)}
