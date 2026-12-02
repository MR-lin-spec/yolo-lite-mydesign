#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 xhf001 bag 导出目录整理为 RC-AutoCalib 可训练数据集。

相机：camera_h120ua_front；点云：lidar_fairy_top（当前仓库以 LiDAR 冒充雷达做管线训练）。
输出布局遵循 report/前处理/模型数据格式及输入方式.md 的 sample_dirs：
  <out>/train/000000/{image.jpg,radar.npy,lidar.npy,meta.json}
  <out>/val/000000/...
同时可将 top 雷达按标定外参投影到前视相机图像，输出到 runs 目录。
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from yololite.data.rc_autocalib_io import (  # noqa: E402
    EXTRINSIC_FILE,
    INTRINSIC_FILE,
    parse_extrinsic,
    parse_intrinsic,
    read_pcd,
    scale_intrinsics_np,
    transform_points,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("/media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/xhf001_202610131709_zx"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/xhf001_202610131709_zx_model_10"),
    )
    parser.add_argument(
        "--intrinsic",
        type=Path,
        default=Path("/media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/camera_h120ua_front-intrinsic.json"),
    )
    parser.add_argument(
        "--extrinsic",
        type=Path,
        default=Path("/media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/lidar_fairy_top-to-camera_h120ua_front-extrinsic.json"),
    )
    parser.add_argument("--crop-h", type=int, default=1080)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-frames", type=int, default=0, help="0=全部同步帧")
    parser.add_argument("--max-points", type=int, default=4096, help="radar.npy 每帧点数上限，0=不限")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rot-range", type=float, default=0.5)
    parser.add_argument("--trans-range", type=float, default=0.7)
    parser.add_argument("--no-perturb", action="store_true", help="T_init 等于 gt_T")
    parser.add_argument("--image-hardlink", action="store_true", help="图像使用硬链接而非复制")
    parser.add_argument(
        "--vis-out",
        type=Path,
        default=Path("/media/yflzh/sdb00/Semi-Supervised-Project/yololite/runs/xhf001_202610131709_zx_10/top_lidar_to_front_camera"),
    )
    parser.add_argument("--vis-frames", type=int, default=6)
    parser.add_argument("--vis-points", type=int, default=0, help="投影点上限，0=全部")
    parser.add_argument("--vis-point-size", type=float, default=4.0,
                        help="投影散点大小 s（matplotlib points^2），默认 4.0")
    parser.add_argument("--visualize-only", action="store_true",
                        help="只重新生成投影图，不重写训练数据集")
    parser.add_argument("--no-visualize", action="store_true")
    parser.add_argument(
        "--compare-old-info",
        type=Path,
        default=Path("/media/yflzh/sdb00/Semi-Supervised-Project/yololite/runs/xhf001_202610131709_zx/top_lidar_to_front_camera/visualization_info.json"),
        help="上一轮（错误标定）可视化记录，含旧 T_gt",
    )
    parser.add_argument("--compare-only", action="store_true",
                        help="只重算逐帧重投影误差与折线图，不重写数据集或投影图")
    parser.add_argument("--no-compare", action="store_true",
                        help="可视化后不生成重投影误差对比")
    return parser.parse_args()


def _time_key(path: Path) -> Optional[int]:
    stem = path.stem
    for prefix in ("", "001_"):
        if stem.startswith(prefix) and stem[len(prefix):].isdigit():
            return int(stem[len(prefix):])
    return None


def find_pairs(camera_dir: Path, lidar_dir: Path) -> List[Tuple[int, Path, Path]]:
    cameras: Dict[int, Path] = {}
    lidars: Dict[int, Path] = {}
    for p in camera_dir.glob("*.jpeg"):
        ts = _time_key(p)
        if ts is not None:
            cameras.setdefault(ts, p)
    for p in lidar_dir.glob("*.pcd"):
        ts = _time_key(p)
        if ts is not None:
            lidars.setdefault(ts, p)
    common = sorted(set(cameras) & set(lidars))
    return [(ts, cameras[ts], lidars[ts]) for ts in common]


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        axis = np.array([1.0, 0.0, 0.0])
    else:
        axis = axis / norm
    kx, ky, kz = axis
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def build_init(gt_T: np.ndarray, seed: int, rot_range: float,
               trans_range: float, enabled: bool) -> Tuple[np.ndarray, dict]:
    if not enabled:
        return gt_T.copy(), {"enabled": False, "rot_vec_deg": [0.0] * 3,
                             "trans_vec_m": [0.0] * 3}
    rng = np.random.default_rng(seed)
    rot_vec = rng.uniform(-abs(rot_range), abs(rot_range), size=3)
    trans_vec = rng.uniform(-abs(trans_range), abs(trans_range), size=3)
    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3] = _rodrigues(rot_vec, float(np.linalg.norm(rot_vec)))
    delta[:3, 3] = trans_vec
    info = {"enabled": True, "rot_vec_deg": np.degrees(rot_vec).tolist(),
            "trans_vec_m": trans_vec.tolist()}
    return gt_T @ delta, info


def prepare_image(src: Path, dst: Path, crop_h: int, hardlink: bool) -> None:
    if hardlink:
        if dst.exists():
            dst.unlink()
        dst.hardlink_to(src)
        return
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图像: {src}")
    if crop_h and img.shape[0] > crop_h:
        img = img[:crop_h]
    if not cv2.imwrite(str(dst), img):
        raise RuntimeError(f"无法写出图像: {dst}")


def write_sample(sample_dir: Path, ts: int, image_src: Path, pcd_src: Path,
                 meta: dict, max_points: int, seed: int, hardlink: bool,
                 crop_h: int) -> Dict[str, float]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    image_path = sample_dir / "image.jpg"
    prepare_image(image_src, image_path, crop_h, hardlink)

    pts, intensity = read_pcd(pcd_src, max_points=max_points, seed=seed)
    radar = pts if intensity is None else np.concatenate([pts, intensity[:, None]], axis=1)
    np.save(sample_dir / "radar.npy", radar.astype(np.float32))

    gt_T = np.asarray(meta["gt_T"], dtype=np.float64)
    lidar_cam = transform_points(pts, gt_T)
    np.save(sample_dir / "lidar.npy", lidar_cam.astype(np.float32))

    sample_meta = dict(meta)
    sample_meta["timestamp"] = ts / 1000.0
    sample_meta["source_camera"] = str(image_src)
    sample_meta["source_lidar"] = str(pcd_src)
    with open(sample_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(sample_meta, f, ensure_ascii=False, indent=2)

    K = np.asarray(meta["cam_K"], dtype=np.float64)
    cam = transform_points(pts, gt_T)
    u = cam[:, 0] * K[0, 0] / np.maximum(cam[:, 2], 1e-6) + K[0, 2]
    v = cam[:, 1] * K[1, 1] / np.maximum(cam[:, 2], 1e-6) + K[1, 2]
    inside = ((cam[:, 2] > 0) & (u >= 0) & (u < meta["image_w"])
              & (v >= 0) & (v < meta["image_h"]))
    return {"points": float(radar.shape[0]),
            "z_positive_ratio": float((cam[:, 2] > 0).mean()),
            "image_inside_ratio": float(inside.mean())}


def draw_projection(image_src: Path, pcd_src: Path, gt_T: np.ndarray, K: np.ndarray,
                    crop_h: int, disp_hw: Tuple[int, int], out_path: Path,
                    max_points: int, seed: int, ts: int, point_size: float = 4.0) -> None:
    img = cv2.imread(str(image_src), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图像: {image_src}")
    if crop_h and img.shape[0] > crop_h:
        img = img[:crop_h]
    H, W = disp_hw
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    K_disp = scale_intrinsics_np(K, (crop_h, W), (H, W))

    pts, intensity, ring = read_pcd(pcd_src, max_points=max_points, seed=seed, with_ring=True)
    cam = transform_points(pts, gt_T)
    valid = cam[:, 2] > 0
    u = cam[:, 0] * K_disp[0, 0] / np.maximum(cam[:, 2], 1e-6) + K_disp[0, 2]
    v = cam[:, 1] * K_disp[1, 1] / np.maximum(cam[:, 2], 1e-6) + K_disp[1, 2]
    inside = valid & (u >= 0) & (u < W) & (v >= 0) & (v < H)

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    color = ring if ring is not None else (intensity if intensity is not None else np.zeros(len(pts)))
    if inside.any():
        sc = ax.scatter(u[inside], v[inside], s=point_size, c=color[inside], cmap="hsv",
                        alpha=0.55, edgecolors="none",
                        vmin=float(np.nanmin(color)), vmax=float(np.nanmax(color)))
        fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01).set_label("LiDAR ring")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_title(f"lidar_fairy_top -> camera_h120ua_front, t={ts} ms, "
                 f"{int(inside.sum())}/{len(pts)} points projected")
    ax.text(0.02, 0.05,
            f"inside ratio: {inside.mean():.1%}\n"
            f"display size: {W}x{H}; source image cropped to {crop_h} rows",
            transform=ax.transAxes, color="white", fontsize=11,
            bbox=dict(facecolor="black", alpha=0.65, pad=6))
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_reprojection_compare(pairs: List[Tuple[int, Path, Path]],
                             T_old: np.ndarray, T_new: np.ndarray,
                             K: np.ndarray, out_dir: Path,
                             old_info_path: Path, new_info_path: Path,
                             source_dir: Path) -> None:
    """逐帧计算旧/新标定的重投影像素位移，写 JSON/MD 并画折线图。"""
    H, W = 1080, 1920

    def project(pts: np.ndarray, T: np.ndarray):
        cam = transform_points(pts, T)
        z = np.maximum(cam[:, 2], 1e-6)
        u = cam[:, 0] * K[0, 0] / z + K[0, 2]
        v = cam[:, 1] * K[1, 1] / z + K[1, 2]
        mask = (cam[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        return u, v, mask

    all_d: List[np.ndarray] = []
    per_frame = []
    for ts, _, pcd_src in pairs:
        pts, _ = read_pcd(pcd_src, max_points=0)
        uo, vo, mo = project(pts, T_old)
        un, vn, mn = project(pts, T_new)
        common = mo & mn
        d = np.hypot(un[common] - uo[common], vn[common] - vo[common])
        all_d.append(d)
        per_frame.append({
            "timestamp_ms": ts,
            "points": int(len(pts)),
            "common_projected": int(common.sum()),
            "shift_mean_px": round(float(d.mean()), 3) if d.size else None,
            "shift_median_px": round(float(np.median(d)), 3) if d.size else None,
            "shift_p90_px": round(float(np.percentile(d, 90)), 3) if d.size else None,
            "shift_max_px": round(float(d.max()), 3) if d.size else None,
            "old_inside_ratio": round(float(mo.mean()), 4),
            "new_inside_ratio": round(float(mn.mean()), 4),
        })

    all_d = np.concatenate(all_d) if all_d else np.array([], dtype=np.float64)
    Rdiff = T_old[:3, :3] @ T_new[:3, :3].T
    rot_deg = float(np.degrees(np.arccos(
        np.clip((np.trace(Rdiff) - 1.0) / 2.0, -1.0, 1.0))))
    trans_m = float(np.linalg.norm(T_new[:3, 3] - T_old[:3, 3]))
    old_inside_mean = float(np.mean([f["old_inside_ratio"] for f in per_frame]))
    new_inside_mean = float(np.mean([f["new_inside_ratio"] for f in per_frame]))

    result = {
        "definition": "重投影误差定义为：同一批 top 雷达三维点，分别用上一轮外参与新外参投影到同一幅 1920x1080 前视相机图像后，对应像素的欧氏位移；无二维真值点对应，故不是标定真值误差。",
        "old_calibration": {"source": str(old_info_path), "T_gt": T_old.tolist(),
                            "note": "上一轮可视化使用的外参（错误标定）"},
        "new_calibration": {"source": str(new_info_path), "T_gt": T_new.tolist(),
                            "note": "本轮使用的新外参（用户确认的正确标定）"},
        "extrinsic_change": {"rotation_deg": round(rot_deg, 6),
                             "translation_m": round(trans_m, 6)},
        "source_dir": str(source_dir),
        "image_size": [W, H],
        "frames_compared": len(pairs),
        "summary": {
            "common_projected_points": int(all_d.size),
            "pixel_shift_mean": round(float(all_d.mean()), 3),
            "pixel_shift_median": round(float(np.median(all_d)), 3),
            "pixel_shift_p90": round(float(np.percentile(all_d, 90)), 3),
            "pixel_shift_max": round(float(all_d.max()), 3),
            "old_inside_ratio_mean": round(old_inside_mean, 4),
            "new_inside_ratio_mean": round(new_inside_mean, 4),
        },
        "per_frame": per_frame,
    }
    with open(out_dir / "reprojection_error_compare.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(1, len(per_frame) + 1)
    ax.plot(x, [f["shift_mean_px"] for f in per_frame], color="tab:blue",
            lw=1.2, label="mean")
    ax.plot(x, [f["shift_median_px"] for f in per_frame], color="tab:green",
            lw=1.2, label="median")
    ax.plot(x, [f["shift_p90_px"] for f in per_frame], color="tab:orange",
            lw=1.2, label="p90")
    ax.axhline(float(all_d.mean()), color="tab:blue", ls="--", alpha=0.5,
               label=f"overall mean={all_d.mean():.2f} px")
    ax.set_xlabel("Frame index (sorted by timestamp)")
    ax.set_ylabel("Reprojection pixel shift (px)")
    ax.set_title("Per-frame reprojection shift: before (old calib) -> after (new calib)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "reprojection_error_curve.png", dpi=150)
    plt.close(fig)

    lines = [
        "# 两次可视化运行的逐帧重投影误差对比",
        "",
        "![逐帧误差折线图](reprojection_error_curve.png)",
        "",
        "- 上一轮外参：`T_old`（保存于旧 run 的 `visualization_info.json`，同 `_extrinsic_07.json`）",
        "- 本轮外参：`T_new`（用户确认的正确标定）",
        "- 定义：同一批 top 雷达三维点分别用 `T_old`/`T_new` 投影到同一幅 1920x1080 图像后，对应像素的欧氏位移；无二维真值点对应，因此不是标定真值误差。",
        "",
        "## 总体结果",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 对比帧数 | {len(pairs)} |",
        f"| 共同投影点数 | {all_d.size} |",
        f"| 外参旋转差 | {rot_deg:.4f} deg |",
        f"| 外参平移差 | {trans_m:.4f} m |",
        f"| 像素位移 mean | {all_d.mean():.3f} px |",
        f"| 像素位移 median | {np.median(all_d):.3f} px |",
        f"| 像素位移 p90 | {np.percentile(all_d, 90):.3f} px |",
        f"| 像素位移 max | {all_d.max():.3f} px |",
        f"| 旧参数投影入图比例（均值） | {old_inside_mean:.2%} |",
        f"| 新参数投影入图比例（均值） | {new_inside_mean:.2%} |",
        "",
        "## 逐帧结果",
        "",
        "| timestamp_ms | 点数 | 共同投影点 | mean(px) | median(px) | p90(px) | max(px) | 旧入图率 | 新入图率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for f in per_frame:
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {:.2%} | {:.2%} |".format(
            f["timestamp_ms"], f["points"], f["common_projected"],
            f["shift_mean_px"], f["shift_median_px"], f["shift_p90_px"], f["shift_max_px"],
            f["old_inside_ratio"], f["new_inside_ratio"]))
    with open(out_dir / "reprojection_error_compare.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[完成] 逐帧误差 JSON/MD: {out_dir / 'reprojection_error_compare.json'}")
    print(f"[完成] 逐帧误差折线图: {out_dir / 'reprojection_error_curve.png'}")
    print(f"旋转差={rot_deg:.4f} deg, 平移差={trans_m:.4f} m, "
          f"像素位移 mean={all_d.mean():.3f} px, median={np.median(all_d):.3f} px, "
          f"p90={np.percentile(all_d, 90):.3f} px")


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    camera_dir = source_dir / "output/camera/camera_h120ua_front"
    lidar_dir = source_dir / "output/lidar/lidar_fairy_top"
    if not camera_dir.is_dir() or not lidar_dir.is_dir():
        raise FileNotFoundError(f"缺少相机或雷达目录: {camera_dir} / {lidar_dir}")

    intr = parse_intrinsic(args.intrinsic)
    gt_T = parse_extrinsic(args.extrinsic)
    T_init, perturb_info = build_init(gt_T, args.seed, args.rot_range,
                                     args.trans_range, not args.no_perturb)
    meta = {
        "cam_K": intr["cam_K"],
        "cam_dist": intr["cam_dist"],
        "image_h": args.crop_h,
        "image_w": intr["image_w"],
        "cam_sensor": intr["sensor"],
        "T_init": T_init.tolist(),
        "gt_T": gt_T.tolist(),
        "radar_frame": "lidar_fairy_top",
        "timestamp_source": "filename_unix_ms",
        "extrinsic_convention": "source_sensor -> camera (P_camera = T @ P_source)",
        "perturbation": perturb_info,
        "_warning": [
            "lidar_fairy_top 是 LiDAR，不是毫米波雷达；本数据集仅用于管线训练/冒烟。",
            "gt_T 来自 LiDAR→相机标定 JSON；T_init 为该标签附近的扰动。",
            f"图像原始高度为 1536，内参声明 {intr['image_h']}；本数据集裁剪前 {args.crop_h} 行。",
        ],
    }

    pairs = find_pairs(camera_dir, lidar_dir)
    if not pairs:
        raise RuntimeError(f"未找到同名时间戳的同步帧: {camera_dir} / {lidar_dir}")
    if args.max_frames > 0:
        pairs = pairs[:args.max_frames]
    n_val = max(1, int(round(len(pairs) * args.val_ratio))) if args.val_ratio > 0 else 0
    n_val = min(n_val, max(0, len(pairs) - 1))
    splits = [("val", pairs[:n_val]), ("train", pairs[n_val:])] if n_val else [("train", pairs)]

    out_dir = args.out_dir.resolve()
    if not args.visualize_only and not args.compare_only:
        stats = []
        for split_name, split_pairs in splits:
            for index, (ts, img_src, pcd_src) in enumerate(split_pairs):
                name = f"{index:06d}"
                sample_dir = out_dir / split_name / name
                sample_stats = write_sample(
                    sample_dir, ts, img_src, pcd_src, meta, args.max_points,
                    args.seed, args.image_hardlink, args.crop_h,
                )
                sample_stats.update({"split": split_name, "name": name, "timestamp": ts / 1000.0})
                stats.append(sample_stats)

        summary = {
            "source_dir": str(source_dir),
            "out_dir": str(out_dir),
            "camera_topic": "/camera/h120ua/front/raw/compressed",
            "lidar_topic": "/lidar/fairy/top",
            "paired_frames": len(pairs),
            "train_frames": sum(1 for s in stats if s["split"] == "train"),
            "val_frames": sum(1 for s in stats if s["split"] == "val"),
            "crop_h": args.crop_h,
            "max_points": args.max_points,
            "stats": stats,
        }
        with open(out_dir / "prepare_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[完成] 数据集已写出: {out_dir} "
              f"(train={summary['train_frames']}, val={summary['val_frames']})")
        ratios = [s["image_inside_ratio"] for s in stats]
        print(f"[校验] 投影到图像内比例: min={min(ratios):.1%}, "
              f"mean={np.mean(ratios):.1%}, max={max(ratios):.1%}")

    vis_out = args.vis_out.resolve()
    vis_out.mkdir(parents=True, exist_ok=True)
    K = np.asarray(meta["cam_K"], dtype=np.float64)
    vis_pairs = pairs if args.vis_frames <= 0 else pairs[:min(args.vis_frames, len(pairs))]

    if not args.no_visualize and not args.compare_only:
        for ts, img_src, pcd_src in vis_pairs:
            draw_projection(
                img_src, pcd_src, gt_T, K, args.crop_h, (1080, 1920),
                vis_out / f"top_lidar_to_front_{ts}.png",
                args.vis_points, args.seed, ts, args.vis_point_size,
            )
        with open(vis_out / "visualization_info.json", "w", encoding="utf-8") as f:
            json.dump({
                "source_dir": str(source_dir),
                "num_images": len(vis_pairs),
                "camera": "camera_h120ua_front",
                "lidar": "lidar_fairy_top",
                "T_gt": gt_T.tolist(),
                "T_init": T_init.tolist(),
                "crop_h": args.crop_h,
                "display_hw": [1080, 1920],
            }, f, ensure_ascii=False, indent=2)
        print(f"[完成] 投影可视化已写出: {vis_out} ({len(vis_pairs)} 张)")

    if not args.no_compare and (not args.no_visualize or args.compare_only):
        old_info_path = args.compare_old_info.resolve()
        if not old_info_path.exists():
            raise FileNotFoundError(f"缺少上一轮可视化记录: {old_info_path}")
        with open(old_info_path, "r", encoding="utf-8") as f:
            old_info = json.load(f)
        T_old = np.asarray(old_info["T_gt"], dtype=np.float64)
        run_reprojection_compare(
            pairs=pairs, T_old=T_old, T_new=gt_T, K=K, out_dir=vis_out,
            old_info_path=old_info_path,
            new_info_path=vis_out / "visualization_info.json",
            source_dir=source_dir,
        )


if __name__ == "__main__":
    main()
