"""数据统计与可视化：类别数量柱状图 + 每个类别带框样本图。"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from yololite.data.utils import IMG_FORMATS, check_det_dataset, img2label_paths
from yololite.utils import LOGGER

_SPLITS = ("train", "val")


def _class_names(data: dict):
    names = data["names"]
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def _read_label(label_path: Path, nc: int):
    """读取 YOLO txt，返回 (类别列表, xywh 列表)。"""
    classes, boxes = [], []
    if not label_path.is_file():
        return classes, boxes
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cls = int(float(parts[0]))
                xywh = np.array(parts[1:5], dtype=np.float32)
            except ValueError:
                continue
            if 0 <= cls < nc and np.isfinite(xywh).all():
                classes.append(cls)
                boxes.append(xywh)
    return classes, boxes


def _scan_split(images_dir: Path, nc: int):
    """统计一个 split 的类别数量，并保留含标注的图像记录。"""
    image_files = sorted(
        p for p in images_dir.rglob("*") if p.suffix.lower().lstrip(".") in IMG_FORMATS
    )
    label_files = [Path(p) for p in img2label_paths([str(p) for p in image_files])]

    counts = np.zeros(nc, dtype=np.int64)
    records = []
    for image_path, label_path in zip(image_files, label_files):
        classes, boxes = _read_label(label_path, nc)
        if classes:
            counts += np.bincount(classes, minlength=nc)
            records.append((image_path, classes, boxes))
    return counts, records


def _plot_class_counts(names: dict, counts: dict, out_path: Path) -> None:
    nc = len(names)
    x = np.arange(nc)
    width = 0.38

    plt.figure(figsize=(max(9, nc * 1.4), 5))
    plt.bar(x - width / 2, counts["train"], width, label="train")
    plt.bar(x + width / 2, counts["val"], width, label="val")
    plt.xticks(x, [f"{i}: {names[i]}" for i in range(nc)], rotation=25, ha="right")
    plt.ylabel("Instances")
    plt.title("Dataset class distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _select_samples(records, nc: int, per_class: int):
    """为每类选取确实包含该类标注的图像，尽量不重复使用同一张图。"""
    chosen = defaultdict(list)
    used = set()
    for image_path, classes, boxes in records:
        for cls in sorted(set(classes)):
            if len(chosen[cls]) < per_class and image_path not in used:
                chosen[cls].append((image_path, classes, boxes))
                used.add(image_path)

    # 若类别较少导致前面未覆盖，再允许复用图像
    for image_path, classes, boxes in records:
        for cls in sorted(set(classes)):
            if len(chosen[cls]) < per_class:
                chosen[cls].append((image_path, classes, boxes))
    return chosen


def _draw_annotated_sample(image_path, classes, boxes, names, target_cls, out_path) -> bool:
    """绘制该图像中所有框，目标类别加粗显示。"""
    image = cv2.imread(str(image_path))
    if image is None:
        LOGGER.warning(f"无法读取图像，跳过样本绘制: {image_path}")
        return False

    height, width = image.shape[:2]
    cmap = plt.get_cmap("tab20")
    for cls, xywh in zip(classes, boxes):
        color_rgb = tuple(int(v * 255) for v in cmap(int(cls) % 20)[:3])
        color_bgr = color_rgb[::-1]
        x, y, bw, bh = xywh
        x1 = int(round((x - bw / 2) * width))
        y1 = int(round((y - bh / 2) * height))
        x2 = int(round((x + bw / 2) * width))
        y2 = int(round((y + bh / 2) * height))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        thickness = 3 if cls == target_cls else 1
        cv2.rectangle(image, (x1, y1), (x2, y2), color_bgr, thickness)
        label = names.get(cls, str(cls))
        if cls == target_cls:
            label = f"[{label}]"
        cv2.putText(
            image,
            label,
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color_bgr,
            thickness,
            cv2.LINE_AA,
        )

    banner = f"Class {target_cls}: {names.get(target_cls, target_cls)}"
    cv2.rectangle(image, (0, 0), (min(width - 1, 420), 26), (0, 0, 0), -1)
    cv2.putText(image, banner, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.imwrite(str(out_path), image)


def plot_data_stats(data_yaml, out_dir, split="train", per_class=1):
    """统计数据类别与数量，并保存柱状图、统计 CSV 和逐类带框样本图。

    Args:
        data_yaml: 数据集 data.yaml 路径。
        out_dir: 输出目录。
        split: 选取逐类样本图像的数据划分（train / val）。
        per_class: 每个类别选取的样本数，默认 1。

    Returns:
        dict: 含 counts / samples 的统计结果。
    """
    data = check_det_dataset(str(data_yaml))
    names = _class_names(data)
    nc = int(data["nc"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts, records = {}, {}
    for name in _SPLITS:
        images_dir = Path(data[name])
        counts[name], records[name] = _scan_split(images_dir, nc)

    _plot_class_counts(names, counts, out_dir / "class_counts.png")

    with open(out_dir / "class_counts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "name", "train", "val", "total"])
        for cls in range(nc):
            writer.writerow(
                [cls, names[cls], counts["train"][cls], counts["val"][cls],
                 int(counts["train"][cls] + counts["val"][cls])]
            )

    sample_split = split if split in records else "train"
    chosen = _select_samples(records[sample_split], nc, per_class)
    samples_dir = out_dir / f"samples_{sample_split}"
    samples_dir.mkdir(parents=True, exist_ok=True)

    sample_paths = {}
    for cls in range(nc):
        sample_paths[cls] = []
        for idx, (image_path, classes, boxes) in enumerate(chosen.get(cls, [])):
            suffix = f"_idx{idx}" if per_class > 1 else ""
            save_path = samples_dir / f"class_{cls}{suffix}_{image_path.name}"
            if _draw_annotated_sample(image_path, classes, boxes, names, cls, save_path):
                sample_paths[cls].append(str(save_path))
        if not sample_paths[cls]:
            LOGGER.warning(f"类别 {cls} ({names[cls]}) 在 {sample_split} 中未找到可用样本")

    with open(out_dir / "sample_images.txt", "w", encoding="utf-8") as f:
        for cls in range(nc):
            f.write(f"{cls} {names[cls]}: {', '.join(sample_paths[cls]) or 'N/A'}\n")

    LOGGER.info(f"数据统计与绘图完成: {out_dir}")
    return {"counts": counts, "samples": sample_paths}
