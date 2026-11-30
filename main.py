# -*- coding: utf-8 -*-
"""RC-AutoCalib 初步测试入口。

两种模式：
  smoke   : 用 manual_calib 现有单帧数据做「管线冒烟测试」。
            注意：现有 PCD 是 LiDAR 而非毫米波雷达，且没有真值外参，
            因此该模式只验证前向/反向能否跑通，loss 不具备论文意义。
  dataset : 读取按 模型数据格式及输入方式.md 准备的样本目录做真实小步训练。

用法：
  python main.py --mode smoke --steps 3
  python main.py --mode dataset --data-dir <数据集目录> --steps 100
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 允许从任意目录直接执行 python /path/to/yololite/main.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch

from yololite.nn import build_rc_autocalib_model
from yololite.nn.modules import scale_intrinsics


# ----------------------------------------------------------------------------
# 文件读取
# ----------------------------------------------------------------------------
def read_pcd(path: Path, max_points: int = 4096, seed: int = 0,
             with_ring: bool = False):
    """读取 PCD（binary / ascii），返回 (N,3) 坐标与可选 intensity(N,)。

    with_ring=True 时返回 (pts, intensity, ring)，供稠密彩色可视化使用。
    """
    fields, sizes, types, counts, n_pts, data_mode = [], [], [], [], 0, "ascii"
    with open(path, "rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"PCD header 不完整: {path}")
            line = raw.decode("latin-1").strip()
            if line.startswith("FIELDS"):
                fields = line.split()[1:]
            elif line.startswith("SIZE"):
                sizes = [int(x) for x in line.split()[1:]]
            elif line.startswith("TYPE"):
                types = line.split()[1:]
            elif line.startswith("COUNT"):
                counts = [int(x) for x in line.split()[1:]]
            elif line.startswith("POINTS"):
                n_pts = int(line.split()[1])
            elif line.startswith("DATA"):
                data_mode = line.split()[1].lower()
                break
        if data_mode == "binary":
            dtype = np.dtype([(name, f"<{t.lower()}{s}")
                              for name, t, s in zip(fields, types, sizes)])
            arr = np.frombuffer(f.read(), dtype=dtype, count=n_pts)
        else:
            arr = np.loadtxt(f, dtype=np.float32, max_rows=n_pts)
            if arr.ndim == 1:
                arr = arr[None, :]

    if "x" in fields and "y" in fields and "z" in fields:
        ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
        if data_mode == "binary":
            pts = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float32)
        else:
            pts = arr[:, [ix, iy, iz]].astype(np.float32)
    else:
        raise ValueError(f"PCD 缺少 x/y/z 字段: {path}")
    intensity = None
    if "intensity" in fields:
        intensity = (arr["intensity"] if data_mode == "binary"
                     else arr[:, fields.index("intensity")]).astype(np.float32)
    ring = None
    if "ring" in fields:
        ring = (arr["ring"] if data_mode == "binary"
                else arr[:, fields.index("ring")]).astype(np.float32)
    valid = np.isfinite(pts).all(axis=1)
    pts = pts[valid]
    intensity = intensity[valid] if intensity is not None else None
    ring = ring[valid] if ring is not None else None
    if max_points and pts.shape[0] > max_points:
        idx = np.random.default_rng(seed).choice(pts.shape[0], max_points, replace=False)
        pts = pts[idx]
        intensity = intensity[idx] if intensity is not None else None
        ring = ring[idx] if ring is not None else None
    if with_ring:
        return pts, intensity, ring
    return pts, intensity


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_model_calib(data_dir: Path) -> Optional[dict]:
    """读取 convert_manual_calib.py 生成的 model_calib.json；不存在则返回 None。"""
    p = data_dir / "model_calib.json"
    return read_json(p) if p.exists() else None


def read_cam_K(data_dir: Path) -> np.ndarray:
    """优先读 *-intrinsic.json 的 cam_K.data，其次读 intrinsics.json 的 fx/fy/cx/cy。"""
    p = data_dir / "camera_h120ua_front-intrinsic.json"
    if p.exists():
        d = read_json(p)
        for v in d.values():
            if "param" in v and "cam_K" in v["param"]:
                return np.asarray(v["param"]["cam_K"]["data"], dtype=np.float64)
    p = data_dir / "intrinsics.json"
    if p.exists():
        d = read_json(p).get("camera_h120ua_front", {})
        return np.array([[d["fx"], 0.0, d["cx"]],
                         [0.0, d["fy"], d["cy"]], [0.0, 0.0, 1.0]])
    raise FileNotFoundError(f"未找到相机内参: {data_dir}")


def read_lidar_to_cam(data_dir: Path) -> np.ndarray:
    """读取 LiDAR→相机 4x4 外参；找不到则给出警告并返回单位阵。"""
    p = data_dir / "lidar_fairy_top-to-camera_h120ua_front-extrinsic.json"
    if not p.exists():
        print(f"[警告] 未找到 LiDAR→相机外参，使用单位阵: {data_dir}")
        return np.eye(4, dtype=np.float64)
    d = read_json(p)
    for v in d.values():
        if "param" in v and "sensor_calib" in v["param"]:
            return np.asarray(v["param"]["sensor_calib"]["data"], dtype=np.float64)
    return np.eye(4, dtype=np.float64)


def load_image(path: Path, crop_h: int, size: Tuple[int, int]) -> torch.Tensor:
    """读取图像（按文件魔数识别，兼容后缀名错误的 JPEG），裁剪并缩放到 (H,W)，返回 RGB 张量。"""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    if crop_h and crop_h < img.shape[0]:
        img = img[:crop_h]
    h, w = size
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()


def transform_points(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


# ----------------------------------------------------------------------------
# 构造批次
# ----------------------------------------------------------------------------
def build_smoke_batch(args) -> Dict[str, torch.Tensor]:
    """用单帧 LiDAR 冒充雷达，构造 (B=1) 训练批次。

    若存在 model_calib.json，则使用其中的 cam_K / T_init / gt_T：
    点云保持源坐标系喂给模型，由模型内部用 T_init 变换；LiDAR 抗噪匹配器
    单独接收已转到相机系的点。否则退回旧行为（预先转相机系 + T=I）。
    """
    data_dir = Path(args.data_dir)
    h, w = args.img_h, args.img_w
    mc = read_model_calib(data_dir)

    image = load_image(data_dir / "0.png", args.crop_h, (h, w))[None]
    if mc is not None:
        K = np.asarray(mc["cam_K"], dtype=np.float64)
        src_size = (mc.get("image_h", 1080), mc.get("image_w", 1920))
    else:
        K = read_cam_K(data_dir)
        src_size = (args.crop_h if args.crop_h else 1080, 1920)
    K = scale_intrinsics(torch.from_numpy(K), src_size, (h, w))

    pts, intensity = read_pcd(data_dir / "0.pcd", args.max_points, args.seed)
    if mc is not None:
        T = torch.as_tensor(mc["T_init"], dtype=torch.float32)[None]
        gt = torch.as_tensor(mc["gt_T"], dtype=torch.float32)[None]
        T_np = np.asarray(mc["T_init"], dtype=np.float64)
        radar_pts = pts
    else:
        T_np = read_lidar_to_cam(data_dir)
        radar_pts = transform_points(pts, T_np)
        T = torch.eye(4, dtype=torch.float32)[None]
        gt = T.clone()
    pts_cam = transform_points(pts, T_np)
    radar = (radar_pts if intensity is None
             else np.concatenate([radar_pts, intensity[:, None]], axis=-1))
    radar = torch.from_numpy(radar.astype(np.float32))[None]
    lidar = torch.from_numpy(pts_cam.astype(np.float32))[None]
    return {"image": image, "radar": radar, "T_init": T,
            "lidar": lidar if args.use_lidar_gt else None, "gt_T": gt}


def build_dataset_batch(args, sample_dirs: List[Path]) -> Dict[str, torch.Tensor]:
    """按文档目录结构读取真实样本；每个样本目录含 image/radar/meta.json。"""
    h, w = args.img_h, args.img_w
    images, radars, inits, gts, lidars = [], [], [], [], []
    for sd in sample_dirs:
        meta = read_json(sd / "meta.json")
        imgs = list(sd.glob("image.*"))
        if not imgs:
            raise FileNotFoundError(f"缺少 image.*: {sd}")
        images.append(load_image(imgs[0], 0, (h, w)))
        K = np.asarray(meta["cam_K"], dtype=np.float64)
        _ = scale_intrinsics(torch.from_numpy(K), (meta.get("image_h", 1080),
                                                  meta.get("image_w", 1920)), (h, w))
        rp = sd / "radar.pcd"
        if rp.exists():
            pts, extra = read_pcd(rp, args.max_points, args.seed)
        else:
            arr = np.load(sd / "radar.npy")
            pts, extra = arr[:, :3], (arr[:, 3] if arr.shape[1] > 3 else None)
        r = pts if extra is None else np.concatenate([pts, extra[:, None]], -1)
        radars.append(torch.from_numpy(r.astype(np.float32)))
        inits.append(torch.from_numpy(np.asarray(meta["T_init"], dtype=np.float32)))
        gts.append(torch.from_numpy(np.asarray(meta["gt_T"], dtype=np.float32)))
        lp = sd / "lidar.npy"
        if lp.exists() and args.use_lidar_gt:
            lidars.append(torch.from_numpy(np.load(lp).astype(np.float32)))
    batch = {
        "image": torch.stack(images),
        "radar": torch.stack(radars),
        "T_init": torch.stack(inits),
        "gt_T": torch.stack(gts),
        "lidar": torch.stack(lidars) if lidars else None,
    }
    return batch


def ensure_minibatch(batch: Dict[str, torch.Tensor], min_bs: int = 2
                     ) -> Dict[str, torch.Tensor]:
    """CompactDescriptor 的 BatchNorm1d 训练时需要 batch>1，单样本时复制补齐。"""
    if batch["image"].shape[0] >= min_bs:
        return batch
    out = {}
    for k, v in batch.items():
        out[k] = v.repeat(min_bs, *([1] * (v.dim() - 1))) if isinstance(v, torch.Tensor) else v
    return out


def find_dataset_samples(root: Path) -> List[Path]:
    samples = sorted(p for p in root.iterdir() if p.is_dir() and (p / "meta.json").exists())
    if not samples:
        raise FileNotFoundError(f"{root} 下没有含 meta.json 的样本目录")
    return samples


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="RC-AutoCalib 初步测试")
    ap.add_argument("--mode", choices=("smoke", "dataset"), default="smoke")
    ap.add_argument("--data-dir", default=str(Path(__file__).parent / "manual_calib"))
    ap.add_argument("--steps", type=int, default=3, help="训练迭代次数")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-h", type=int, default=256)
    ap.add_argument("--img-w", type=int, default=456)
    ap.add_argument("--crop-h", type=int, default=1080,
                    help="图像裁剪高度；0 表示不裁剪（内参需与实际尺寸一致）")
    ap.add_argument("--max-points", type=int, default=4096)
    ap.add_argument("--bev-size", type=int, nargs=2, default=(200, 200))
    ap.add_argument("--bev-resolution", type=float, default=0.8)
    ap.add_argument("--fv-max-tokens", type=int, default=512)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "rc_calib_smoke.pt"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-lidar-gt", dest="use_lidar_gt", action="store_false",
                    help="禁用抗噪匹配器的 LiDAR 真值")
    ap.set_defaults(use_lidar_gt=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    data_dir = Path(args.data_dir)

    if args.mode == "smoke":
        mc = read_model_calib(data_dir)
        if mc is not None:
            K0 = np.asarray(mc["cam_K"], dtype=np.float64)
            src_size = (mc.get("image_h", 1080), mc.get("image_w", 1920))
            print(f"[提示] 使用 {data_dir / 'model_calib.json'} 的内外参（LiDAR→相机外参充当雷达外参）。")
        else:
            K0 = read_cam_K(data_dir)
            src_size = (args.crop_h if args.crop_h else 1080, 1920)
            print("[提示] 未找到 model_calib.json，回退到原始 JSON；T_init=gt_T=I。")
        K0 = scale_intrinsics(torch.from_numpy(K0), src_size,
                              (args.img_h, args.img_w)).numpy()
        print("[提示] smoke 模式使用 LiDAR 冒充雷达，loss 仅用于验证管线。")
    else:
        samples = find_dataset_samples(data_dir)
        K0 = np.asarray(read_json(samples[0] / "meta.json")["cam_K"], dtype=np.float64)
        K0 = scale_intrinsics(
            torch.from_numpy(K0),
            (read_json(samples[0] / "meta.json").get("image_h", 1080),
             read_json(samples[0] / "meta.json").get("image_w", 1920)),
            (args.img_h, args.img_w),
        ).numpy()

    cfg = dict(
        C=64, hidden=64, d_k=32, mlp_hidden=64, d_desc=32, r=4,
        img_size=(args.img_h, args.img_w), bev_size=tuple(args.bev_size),
        cam_K=K0.tolist(),
        bev_resolution=args.bev_resolution, bev_origin=(0.0, 0.0),
        ground_offset=0.0, pseudo_stride=4,
        fv_max_tokens=args.fv_max_tokens, bev_max_tokens=0,
        pretrained_semantic=False, share_backbone=False,
        use_3d_matcher=args.use_lidar_gt, N=3, beta=0.1, lam=0.75,
    )
    model = build_rc_autocalib_model(cfg).to(device).train()

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    for step in range(args.steps):
        t0 = time.time()
        if args.mode == "smoke":
            batch = build_smoke_batch(args)
        else:
            dirs = [samples[(step + k) % len(samples)]
                    for k in range(min(2, len(samples)))]
            batch = build_dataset_batch(args, dirs)
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                 for k, v in batch.items()}
        batch = ensure_minibatch(batch)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch["image"], batch["radar"], batch["T_init"],
                    batch.get("lidar"), batch["gt_T"])
        loss = out["loss"]
        loss.backward()
        optimizer.step()
        print(f"step {step + 1}/{args.steps}  loss={loss.item():.6f}  "
              f"calib={out['loss_calib'].item():.6f}  "
              f"match={out['loss_matching'].item():.6f}  "
              f"dt={time.time() - t0:.2f}s", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg, "steps": args.steps}, out_path)
    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
