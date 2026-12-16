#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
augdata_moe.py —— MoE 思想的 YOLO 数据集类别平衡增强

核心设计（对照 MoE）：
  - Expert  : 8 个独立增强专家，每个专家封装一种变换（图像+标签同步）
  - Router  : 门控网络，根据"当前类缺口 + 专家历史使用次数"动态分配
  - Top-K=1 : 每张复制图只激活 1 个专家（稀疏激活），保证增强可解释、不叠加
  - Load Balancing: 辅助损失式惩罚，防止某个专家被过度使用（专家塌缩）

新增：
  - --targets 可按类指定增强目标实例数（覆盖 --target），未指定则走默认

用法:
    python augdata_moe.py --yaml data.yaml --splits train --target 200 --max-copy 20
    python augdata_moe.py --yaml data.yaml --splits train --targets "0:500,1:800,2:300"
"""

import argparse
import os
import random
import shutil
from collections import defaultdict

import cv2
import numpy as np
import yaml


# ============ 标签读写 ============

def load_labels(path):
    boxes = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = line.split()
            boxes.append({"cls": int(float(p[0])), "cx": float(p[1]),
                          "cy": float(p[2]), "w": float(p[3]), "h": float(p[4])})
    return boxes


def save_labels(path, boxes):
    with open(path, "w", encoding="utf-8") as f:
        for b in boxes:
            f.write(f"{b['cls']} {b['cx']:.6f} {b['cy']:.6f} "
                    f"{b['w']:.6f} {b['h']:.6f}\n")


def count_labels(path):
    cnt = defaultdict(int)
    for b in load_labels(path):
        cnt[b["cls"]] += 1
    return cnt


def clip_boxes(boxes, min_wh=0.005):
    out = []
    for b in boxes:
        x1, y1 = max(0.0, b["cx"] - b["w"] / 2), max(0.0, b["cy"] - b["h"] / 2)
        x2, y2 = min(1.0, b["cx"] + b["w"] / 2), min(1.0, b["cy"] + b["h"] / 2)
        w, h = x2 - x1, y2 - y1
        if w < min_wh or h < min_wh:
            continue
        out.append({"cls": b["cls"], "cx": (x1 + x2) / 2,
                    "cy": (y1 + y2) / 2, "w": w, "h": h})
    return out


# ============ Experts ============
def e_photometric(img, boxes):
    return cv2.convertScaleAbs(img, alpha=random.uniform(0.6, 1.4),
                               beta=random.uniform(-40, 40)), boxes


def e_color(img, boxes):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + random.uniform(-25, 25)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.6, 1.5), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.7, 1.3), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR), boxes


def e_noise(img, boxes):
    noise = np.random.normal(0, random.uniform(5, 15), img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8), boxes


def e_blur(img, boxes):
    k = random.choice([3, 5])
    return cv2.GaussianBlur(img, (k, k), 0), boxes


def e_sharpen(img, boxes):
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float32)
    return cv2.filter2D(img, -1, kernel), boxes


def e_flip(img, boxes):
    if random.random() < 0.7:
        img = cv2.flip(img, 1)
        for b in boxes:
            b["cx"] = 1.0 - b["cx"]
    else:
        img = cv2.flip(img, 0)
        for b in boxes:
            b["cy"] = 1.0 - b["cy"]
    return img, boxes


def e_scale_translate(img, boxes):
    s = random.uniform(0.7, 1.3)
    tx, ty = random.uniform(-0.15, 0.15), random.uniform(-0.15, 0.15)
    h, w = img.shape[:2]
    M = np.array([[s, 0, tx * w], [0, s, ty * h]], dtype=np.float32)
    img = cv2.warpAffine(img, M, (w, h), borderValue=(114, 114, 114))
    new = [{"cls": b["cls"], "cx": b["cx"] * s + tx, "cy": b["cy"] * s + ty,
            "w": b["w"] * s, "h": b["h"] * s} for b in boxes]
    return img, new


def e_occlusion(img, boxes):
    h, w = img.shape[:2]
    for _ in range(random.randint(1, 3)):
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        bw, bh = int(w * random.uniform(0.05, 0.2)), int(h * random.uniform(0.05, 0.2))
        color = tuple(int(c) for c in np.random.randint(0, 255, 3))
        cv2.rectangle(img, (x, y), (min(x + bw, w), min(y + bh, h)), color, -1)
    return img, boxes


EXPERTS = [
    ("photometric", e_photometric),
    ("color",       e_color),
    ("noise",       e_noise),
    ("blur",        e_blur),
    ("sharpen",     e_sharpen),
    ("flip",        e_flip),
    ("scale_shift", e_scale_translate),
    ("occlusion",   e_occlusion),
]


# ============ Router ============
class MoERouter:
    def __init__(self, n_experts, balance_alpha=1.0, temperature=1.0):
        self.n = n_experts
        self.alpha = balance_alpha
        self.temp = temperature
        self.usage = np.zeros(n_experts, dtype=np.float64)

    def route(self, class_id=None):
        total = self.usage.sum()
        freq = np.ones(self.n) / self.n if total < 1 else self.usage / total
        balance = self.alpha * (1.0 / self.n - freq)

        prior = np.zeros(self.n)
        if class_id in (0, 1):
            prior[4] += 0.3; prior[5] += 0.3; prior[6] += 0.3
        elif class_id == 2:
            prior[1] += 0.3; prior[2] += 0.3
        elif class_id == 3:
            prior[7] += 0.3; prior[3] += 0.3; prior[6] += 0.3

        logits = (balance + prior) / self.temp + np.random.gumbel(0, 0.3, self.n)
        idx = int(np.argmax(logits))
        self.usage[idx] += 1
        return idx

    def report(self):
        total = self.usage.sum()
        return {EXPERTS[i][0]: int(self.usage[i]) for i in range(self.n) if self.usage[i] > 0} \
             | {"total": int(total)}


# ============ 辅助 ============

def parse_targets(s):                              # ★ 新增
    """解析按类目标, 例 '0:500,1:800' 或 '0=500 1=800'"""
    if not s:
        return {}
    out = {}
    for item in s.replace(" ", ",").split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.replace("=", ":").split(":")
        out[int(k)] = int(v)
    return out


def find_split_dirs(root, split):
    imgs = os.path.join(root, split, "images")
    labs = os.path.join(root, split, "labels")
    if os.path.isdir(imgs) and os.path.isdir(labs):
        return imgs, labs
    raise FileNotFoundError(f"找不到 {imgs} 或 {labs}，请检查目录结构")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--splits", default="val")
    ap.add_argument("--target", type=int, default=0,
                    help="未在 --targets 中指定类别的默认目标实例数（0=自动取最大类）")
    ap.add_argument("--targets", default="",          # ★ 新增
                    help="按类指定目标实例数，例 '0:500,1:800'")
    ap.add_argument("--max-copy", type=int, default=20)
    ap.add_argument("--balance-alpha", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    user_targets = parse_targets(args.targets)        # ★ 新增

    cfg = yaml.safe_load(open(args.yaml, "r", encoding="utf-8"))
    root, names, nc = cfg["path"], cfg.get("names", {}), int(cfg.get("nc", 4))
    out_root = args.out or (root.rstrip("/") + "_moe")
    os.makedirs(out_root, exist_ok=True)

    router = MoERouter(len(EXPERTS), args.balance_alpha, args.temperature)

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        src_imgs, src_labs = find_split_dirs(root, split)
        dst_imgs = os.path.join(out_root, split, "images")
        dst_labs = os.path.join(out_root, split, "labels")
        os.makedirs(dst_imgs, exist_ok=True)
        os.makedirs(dst_labs, exist_ok=True)

        total, file_classes = defaultdict(int), {}
        for fn in sorted(os.listdir(src_labs)):
            if not fn.endswith(".txt"):
                continue
            stem = os.path.splitext(fn)[0]
            cnt = count_labels(os.path.join(src_labs, fn))
            if cnt:
                file_classes[stem] = set(cnt)
                for c, n in cnt.items():
                    total[c] += n
        if not total:
            continue

        default_target = args.target or max(total.values())         # ★
        class_target = {c: user_targets.get(c, default_target)      # ★
                        for c in range(nc)}

        print(f"\n=== {split} === 原始: "
              f"{ {names.get(c,c): n for c,n in sorted(total.items())} }")
        print(f"  默认目标={default_target}, "
              f"每类目标={ {names.get(c,c): class_target[c] for c in range(nc)} }")

        for d in (src_imgs, src_labs):
            for fn in os.listdir(d):
                shutil.copy2(os.path.join(d, fn),
                             os.path.join(dst_imgs if d == src_imgs else dst_labs, fn))

        for c in range(nc):
            need = class_target[c] - total[c]                        # ★
            if need <= 0:
                continue
            cands = sorted([s for s, cs in file_classes.items() if c in cs],
                           key=lambda s: -len(file_classes[s]))
            if not cands:
                print(f"  [警告] 类 {names.get(c,c)} 无样本")
                continue

            copies, i = 0, 0
            while need > 0 and copies < args.max_copy * len(cands):
                stem = cands[i % len(cands)]
                i += 1
                boxes = load_labels(os.path.join(src_labs, stem + ".txt"))
                if not any(b["cls"] == c for b in boxes):
                    continue
                img = None
                for ext in (".jpg", ".jpeg", ".png", ".bmp"):
                    p = os.path.join(src_imgs, stem + ext)
                    if os.path.exists(p):
                        img = cv2.imread(p)
                        break
                if img is None:
                    continue

                e_idx = router.route(class_id=c)
                e_name, e_func = EXPERTS[e_idx]
                aug_img, aug_boxes = e_func(img, [dict(b) for b in boxes])
                aug_boxes = clip_boxes(aug_boxes)
                if not aug_boxes:
                    continue

                ns = f"{stem}_e{e_idx}_{copies}"
                cv2.imwrite(os.path.join(dst_imgs, ns + ".jpg"), aug_img)
                save_labels(os.path.join(dst_labs, ns + ".txt"), aug_boxes)
                need -= sum(1 for b in aug_boxes if b["cls"] == c)
                copies += 1

            print(f"  {names.get(c,c)}: 增强复制 {copies} 张 (专家分布: "
                  f"{router.report()})")

    out_yaml = os.path.join(out_root, "data_balanced.yaml")
    with open(out_yaml, "w", encoding="utf-8") as f:
        f.write(f"path: {out_root}\ntrain: train/images\nval: val/images\n"
                f"nc: {nc}\nnames:\n")
        for k, v in names.items():
            f.write(f"  {k}: {v}\n")

    print(f"\n完成，新 yaml: {out_yaml}")
    print(f"专家总调用统计: {router.report()}")


if __name__ == "__main__":
    main()