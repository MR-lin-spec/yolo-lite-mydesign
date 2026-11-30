# -*- coding: utf-8 -*-
"""把 manual_calib 的原始标定 JSON / PCD 转成 RC-AutoCalib 可直接读取的格式。

输入：
  manual_calib/camera_h120ua_front-intrinsic.json
      param.cam_K.data (3x3)  -> 模型 cfg 的 cam_K
      param.cam_dist.data     -> 畸变系数（信息保留，模型当前不做去畸变）
  manual_calib/lidar_fairy_top-to-camera_h120ua_front-extrinsic.json
      param.sensor_calib.data (4x4) -> 点云->相机外参，作为 T_init / gt_T

输出（默认写在 manual_calib/）：
  model_calib.json    含 cam_K / cam_dist / image_h / image_w / T_init / gt_T
  radar.npy           (N,4) 源传感器坐标系 xyz + intensity，配合 T_init 使用
  radar_camera.npy    (N,4) 已变换到相机坐标系 xyz + intensity，配合 T_init=I 使用

注意：源 PCD 来自 LiDAR（有 ring 字段），不是毫米波雷达。转换只解决**格式**问题，
不赋予其雷达语义；转换结果用于管线冒烟测试，不代表真实雷达-相机标定。

用法：
  python convert_manual_calib.py
  python convert_manual_calib.py --data-dir /path/to/manual_calib --to-png
"""

import argparse
import json
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

# 使脚本可以从任意目录运行，并复用 main.py 的 PCD 读取函数
sys_path = str(Path(__file__).resolve().parent)
if sys_path not in __import__("sys").path:
    __import__("sys").path.insert(0, sys_path)

from main import read_pcd, transform_points  # noqa: E402


INTRINSIC_FILE = "camera_h120ua_front-intrinsic.json"
EXTRINSIC_FILE = "lidar_fairy_top-to-camera_h120ua_front-extrinsic.json"


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_intrinsic(path: Path) -> Dict:
    """提取 cam_K(3x3)、cam_dist(1x8) 与内参声明的图像尺寸。"""
    d = read_json(path)
    for v in d.values():
        p = v.get("param", {})
        if "cam_K" in p:
            K = np.asarray(p["cam_K"]["data"], dtype=np.float64)
            if K.shape != (3, 3):
                raise ValueError(f"cam_K 形状应为 (3,3)，实际 {K.shape}")
            dist = np.asarray(p.get("cam_dist", {}).get("data", [[0.0] * 8]), dtype=np.float64)
            return {
                "cam_K": K.tolist(),
                "cam_dist": dist.tolist(),
                "image_w": int(p.get("img_dist_w", 1920)),
                "image_h": int(p.get("img_dist_h", 1080)),
                "sensor": v.get("sensor_name", "camera_h120ua_front"),
            }
    raise ValueError(f"未在 {path} 中找到 cam_K")


def parse_extrinsic(path: Path) -> np.ndarray:
    """提取 LiDAR→相机 4x4 外参，并校验旋转块正交、最后一行为 [0,0,0,1]。"""
    d = read_json(path)
    for v in d.values():
        p = v.get("param", {})
        if "sensor_calib" in p:
            T = np.asarray(p["sensor_calib"]["data"], dtype=np.float64)
            if T.shape != (4, 4):
                raise ValueError(f"sensor_calib 形状应为 (4,4)，实际 {T.shape}")
            R = T[:3, :3]
            ortho_err = float(np.abs(R @ R.T - np.eye(3)).max())
            det = float(np.linalg.det(R))
            print(f"外参校验: ortho_err={ortho_err:.3e}, det(R)={det:.6f}")
            if ortho_err > 1e-3 or abs(det - 1.0) > 1e-3:
                raise ValueError("外参旋转块不是合法旋转矩阵，请检查数据源")
            if not np.allclose(T[3], [0, 0, 0, 1]):
                raise ValueError("外参最后一行应为 [0,0,0,1]")
            return T
    raise ValueError(f"未在 {path} 中找到 sensor_calib")


def detect_image(path: Path) -> str:
    """按文件魔数识别真实图像格式（后缀可能与实际格式不符）。"""
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    return "UNKNOWN"


def convert(data_dir: Path, out_json: Path, radar_out: Path,
            camera_out: Path, to_png: bool, max_points: int, no_pcd: bool) -> None:
    intr = parse_intrinsic(data_dir / INTRINSIC_FILE)
    T = parse_extrinsic(data_dir / EXTRINSIC_FILE)

    # 图像尺寸核对（信息性警告，不阻止转换）
    img_path = data_dir / "0.png"
    if img_path.exists():
        fmt = detect_image(img_path)
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        print(f"图像: {img_path.name} 实际格式={fmt} 尺寸={img.shape[1]}x{img.shape[0]} "
              f"(内参声明 {intr['image_w']}x{intr['image_h']})")
        if (img.shape[1], img.shape[0]) != (intr["image_w"], intr["image_h"]):
            print("[警告] 图像尺寸与内参声明不一致：请裁剪/缩放图像并同步缩放 cam_K。")
        if to_png and fmt == "JPEG":
            png_path = data_dir / "0_converted.png"
            cv2.imwrite(str(png_path), img)
            print(f"已写出真正 PNG: {png_path}")

    result = {
        "cam_K": intr["cam_K"],
        "cam_dist": intr["cam_dist"],
        "image_h": intr["image_h"],
        "image_w": intr["image_w"],
        "cam_sensor": intr["sensor"],
        "T_init": T.tolist(),
        "gt_T": T.tolist(),
        "_source": {
            "intrinsic": INTRINSIC_FILE,
            "extrinsic": EXTRINSIC_FILE,
            "extrinsic_convention": "source_sensor -> camera (P_camera = T @ P_source)",
        },
        "_warning": [
            "源 PCD 为 LiDAR，不是毫米波雷达；本转换仅解决格式，不具备雷达语义。",
            "T_init 与 gt_T 均取自 LiDAR->相机外参，仅供 smoke 测试，不能作为雷达标定真值。",
            "图像若被裁剪/缩放，cam_K 必须同步缩放后写入本文件。",
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"已写出内外参: {out_json}")

    if no_pcd:
        return
    pcd_path = data_dir / "0.pcd"
    if not pcd_path.exists():
        print(f"[跳过] 未找到 {pcd_path}")
        return
    pts, intensity = read_pcd(pcd_path, max_points=max_points)
    if intensity is None:
        arr = pts
    else:
        arr = np.concatenate([pts, intensity[:, None]], axis=1)
    arr = arr.astype(np.float32)
    np.save(radar_out, arr)
    cam_pts = transform_points(pts, T)
    cam_arr = (cam_pts if intensity is None
               else np.concatenate([cam_pts, intensity[:, None]], axis=1)).astype(np.float32)
    np.save(camera_out, cam_arr)
    print(f"已写出源坐标系点云: {radar_out} shape={arr.shape} (配合 T_init 使用)")
    print(f"已写出相机系点云:   {camera_out} shape={cam_arr.shape} (配合 T_init=I 使用)")


def main() -> None:
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="manual_calib 内外参/点云格式转换")
    ap.add_argument("--data-dir", default=str(root / "manual_calib"))
    ap.add_argument("--out", default=None, help="model_calib.json 输出路径")
    ap.add_argument("--radar-out", default=None, help="radar.npy 输出路径")
    ap.add_argument("--camera-out", default=None, help="radar_camera.npy 输出路径")
    ap.add_argument("--to-png", action="store_true", help="把 JPEG 误命名的 0.png 另存为真 PNG")
    ap.add_argument("--max-points", type=int, default=0, help="点云下采样上限；0 表示全部")
    ap.add_argument("--no-pcd", action="store_true", help="只转换 JSON，不转换点云")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_json = Path(args.out) if args.out else data_dir / "model_calib.json"
    radar_out = Path(args.radar_out) if args.radar_out else data_dir / "radar.npy"
    camera_out = Path(args.camera_out) if args.camera_out else data_dir / "radar_camera.npy"
    convert(data_dir, out_json, radar_out, camera_out,
            args.to_png, args.max_points, args.no_pcd)


if __name__ == "__main__":
    main()
