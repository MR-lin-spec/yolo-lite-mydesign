# -*- coding: utf-8 -*-
"""RC-AutoCalib 输入侧工具（data 层）。

只负责：标定 JSON / PCD / 图像读取、内外参转换、点云与图像预处理、批次组装。
不依赖模型定义、不依赖可视化代码；输出为张量/字典，由上层消费。

独立运行（原始标定文件转模型格式）：
  python yololite/data/rc_autocalib_io.py --data-dir yololite/manual_calib
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

INTRINSIC_FILE = "camera_h120ua_front-intrinsic.json"
EXTRINSIC_FILE = "lidar_fairy_top-to-camera_h120ua_front-extrinsic.json"


@dataclass
class CalibInputConfig:
    """输入预处理配置；与 CLI / 模型解耦，全部为显式字段。"""
    data_dir: Path
    img_h: int = 256
    img_w: int = 456
    crop_h: int = 1080
    max_points: int = 4096
    seed: int = 0
    use_lidar_gt: bool = True
    layout: str = "auto"
    image_name: str = "0.png"
    radar_name: str = "radar.npy"
    calib_name: str = "model_calib.json"


# ----------------------------------------------------------------------------
# 基础读取
# ----------------------------------------------------------------------------
def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_pcd(path: Path, max_points: int = 4096, seed: int = 0,
             with_ring: bool = False):
    """读取 PCD（binary/ascii）→ pts(N,3), intensity(N,)，可选 ring(N,)。"""
    fields, sizes, types, n_pts, data_mode = [], [], [], 0, "ascii"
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
    if not all(k in fields for k in ("x", "y", "z")):
        raise ValueError(f"PCD 缺少 x/y/z 字段: {path}")
    if data_mode == "binary":
        pts = np.stack([arr["x"], arr["y"], arr["z"]], -1).astype(np.float32)
    else:
        pts = arr[:, [fields.index(k) for k in ("x", "y", "z")]].astype(np.float32)

    def col(name):
        if name not in fields:
            return None
        return (arr[name] if data_mode == "binary" else arr[:, fields.index(name)]).astype(np.float32)

    intensity, ring = col("intensity"), col("ring")
    valid = np.isfinite(pts).all(1)
    pts = pts[valid]
    intensity = intensity[valid] if intensity is not None else None
    ring = ring[valid] if ring is not None else None
    if max_points and pts.shape[0] > max_points:
        idx = np.random.default_rng(seed).choice(pts.shape[0], max_points, False)
        pts = pts[idx]
        intensity = intensity[idx] if intensity is not None else None
        ring = ring[idx] if ring is not None else None
    if with_ring:
        return pts, intensity, ring
    return pts, intensity


def read_cam_K(data_dir: Path) -> np.ndarray:
    """优先读 *-intrinsic.json 的 cam_K.data，其次读 intrinsics.json。"""
    p = Path(data_dir) / INTRINSIC_FILE
    if p.exists():
        for v in read_json(p).values():
            if "param" in v and "cam_K" in v["param"]:
                return np.asarray(v["param"]["cam_K"]["data"], dtype=np.float64)
    p = Path(data_dir) / "intrinsics.json"
    if p.exists():
        d = read_json(p).get("camera_h120ua_front", {})
        return np.array([[d["fx"], 0.0, d["cx"]],
                         [0.0, d["fy"], d["cy"]], [0.0, 0.0, 1.0]])
    raise FileNotFoundError(f"未找到相机内参: {data_dir}")


def read_lidar_to_cam(data_dir: Path) -> np.ndarray:
    """LiDAR→相机 4×4 外参；缺失时返回单位阵并提示。"""
    p = Path(data_dir) / EXTRINSIC_FILE
    if not p.exists():
        print(f"[警告] 未找到 LiDAR→相机外参，使用单位阵: {data_dir}")
        return np.eye(4, dtype=np.float64)
    for v in read_json(p).values():
        if "param" in v and "sensor_calib" in v["param"]:
            return np.asarray(v["param"]["sensor_calib"]["data"], dtype=np.float64)
    return np.eye(4, dtype=np.float64)


def read_model_calib(data_dir: Path) -> Optional[dict]:
    """读取 convert_manual_calib 生成的 model_calib.json。"""
    p = Path(data_dir) / "model_calib.json"
    return read_json(p) if p.exists() else None


def scale_intrinsics_np(K: np.ndarray, src_hw: Tuple[int, int],
                        dst_hw: Tuple[int, int]) -> np.ndarray:
    """图像缩放后同步缩放内参（纯 numpy，避免依赖 nn 层）。"""
    K = np.asarray(K, dtype=np.float64).copy()
    sy = dst_hw[0] / src_hw[0]
    sx = dst_hw[1] / src_hw[1]
    K[0] *= sx
    K[1] *= sy
    return K


def load_image(path: Path, crop_h: int, size: Tuple[int, int]) -> torch.Tensor:
    """按文件魔数读取图像（兼容后缀名错误），裁剪/缩放后返回 RGB 张量 (3,H,W)。"""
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
    """源坐标系点云 → 相机系：P_cam = P_src @ R.T + t。"""
    return np.asarray(pts)[:, :3] @ T[:3, :3].T + T[:3, 3]


def detect_image_format(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    return "UNKNOWN"


# ----------------------------------------------------------------------------
# 批次组装
# ----------------------------------------------------------------------------
def build_smoke_batch(cfg: CalibInputConfig) -> Dict[str, Optional[torch.Tensor]]:
    """单帧冒烟批次：优先用 model_calib.json；否则用原始外参 + T=I。"""
    data_dir = Path(cfg.data_dir)
    mc = read_model_calib(data_dir)
    image = load_image(data_dir / "0.png", cfg.crop_h, (cfg.img_h, cfg.img_w))[None]
    if mc is not None:
        K = np.asarray(mc["cam_K"], dtype=np.float64)
        src_hw = (mc.get("image_h", 1080), mc.get("image_w", 1920))
    else:
        K = read_cam_K(data_dir)
        src_hw = (cfg.crop_h or 1080, 1920)
    _ = scale_intrinsics_np(K, src_hw, (cfg.img_h, cfg.img_w))  # 模型 cfg 已缩放 K，此处仅校验

    pts, intensity = read_pcd(data_dir / "0.pcd", cfg.max_points, cfg.seed)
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
    radar = radar_pts if intensity is None else np.concatenate([radar_pts, intensity[:, None]], -1)
    return {
        "image": image,
        "radar": torch.from_numpy(np.asarray(radar, dtype=np.float32))[None],
        "T_init": T,
        "gt_T": gt,
        "lidar": torch.from_numpy(pts_cam.astype(np.float32))[None] if cfg.use_lidar_gt else None,
    }


def find_dataset_samples(root: Path) -> List[Path]:
    """原规范布局：根目录下含 meta.json 的样本子目录。"""
    samples = sorted(p for p in Path(root).iterdir()
                     if p.is_dir() and (p / "meta.json").exists())
    if not samples:
        raise FileNotFoundError(f"{root} 下没有含 meta.json 的样本目录")
    return samples


def discover_samples(root: Path, layout: str = "auto",
                     calib_name: str = "model_calib.json") -> List[Path]:
    """发现样本目录：sample_dirs（多帧）/ flat（单帧根目录）/ auto（自动）。"""
    root = Path(root)
    try:
        samples = find_dataset_samples(root)
        if layout in ("auto", "sample_dirs"):
            return samples
    except FileNotFoundError:
        if layout == "sample_dirs":
            raise
    if layout in ("auto", "flat"):
        has_calib = ((root / calib_name).exists() or (root / "meta.json").exists())
        has_data = ((root / "0.png").exists() or (root / "image.jpg").exists()
                    or (root / "0.pcd").exists() or (root / "radar.npy").exists())
        if has_calib and has_data:
            return [root]
    raise FileNotFoundError(
        f"{root} 下既无 meta.json 样本目录，也不是含 {calib_name} 的 flat 单帧目录"
    )


def read_sample_meta(sd: Path, calib_name: str = "model_calib.json") -> dict:
    """优先 meta.json，其次 model_calib.json。"""
    for name in ("meta.json", calib_name):
        p = Path(sd) / name
        if p.exists():
            return read_json(p)
    raise FileNotFoundError(f"{sd} 下缺少 meta.json / {calib_name}")


def build_dataset_batch(cfg: CalibInputConfig, sample_dirs: List[Path]
                        ) -> Dict[str, Optional[torch.Tensor]]:
    """读取样本目录（支持 sample_dirs 与 flat 单帧）并组装 batch。"""
    images, radars, inits, gts, lidars = [], [], [], [], []
    imu_sequences, imu_timestamps, camera_timestamps = [], [], []
    for sd in sample_dirs:
        sd = Path(sd)
        meta = read_sample_meta(sd, cfg.calib_name)
        img_path = sd / cfg.image_name
        if not img_path.exists():
            imgs = sorted(sd.glob("image.*"))
            if not imgs:
                raise FileNotFoundError(f"缺少图像: {sd}")
            img_path = imgs[0]
        images.append(load_image(img_path, 0, (cfg.img_h, cfg.img_w)))
        K = np.asarray(meta["cam_K"], dtype=np.float64)
        _ = scale_intrinsics_np(K, (meta.get("image_h", 1080), meta.get("image_w", 1920)),
                                (cfg.img_h, cfg.img_w))
        rp = sd / cfg.radar_name
        if not rp.exists():
            rp = sd / "radar.pcd" if (sd / "radar.pcd").exists() else sd / "0.pcd"
        if rp.suffix.lower() == ".pcd":
            pts, extra = read_pcd(rp, cfg.max_points, cfg.seed)
        else:
            arr = np.load(rp)
            pts, extra = arr[:, :3], (arr[:, 3] if arr.shape[1] > 3 else None)
        r = pts if extra is None else np.concatenate([pts, extra[:, None]], -1)
        radars.append(torch.from_numpy(np.asarray(r, dtype=np.float32)))
        if meta.get("T_init") is not None:
            inits.append(torch.from_numpy(np.asarray(meta["T_init"], dtype=np.float32)))
        gts.append(torch.from_numpy(np.asarray(meta["gt_T"], dtype=np.float32)))
        lp = sd / "lidar.npy"
        if lp.exists() and cfg.use_lidar_gt:
            lidars.append(torch.from_numpy(np.load(lp).astype(np.float32)))
        imu_path = sd / "imu.npz"
        if imu_path.exists():
            with np.load(imu_path) as imu_data:
                imu_sequences.append(torch.from_numpy(imu_data["imu_seq"].astype(np.float32)))
                imu_timestamps.append(torch.from_numpy(imu_data["imu_ts"].astype(np.float64)))
                camera_timestamps.append(torch.from_numpy(imu_data["cam_ts"].astype(np.float64)))
    if inits and len(inits) != len(sample_dirs):
        raise ValueError("同一 batch 中不能混合含 T_init 与不含 T_init 的样本")
    batch = {
        "image": torch.stack(images),
        "radar": torch.stack(radars),
        "T_init": torch.stack(inits) if inits else None,
        "gt_T": torch.stack(gts),
        "lidar": torch.stack(lidars) if lidars else None,
    }
    if imu_sequences:
        if len(imu_sequences) != len(sample_dirs):
            raise ValueError("同一 batch 中不能混合含 IMU 与不含 IMU 的样本")
        batch.update({
            "imu_seq": torch.stack(imu_sequences),
            "imu_ts": torch.stack(imu_timestamps),
            "cam_ts": torch.stack(camera_timestamps),
        })
    return batch


def ensure_minibatch(batch: Dict, min_bs: int = 2) -> Dict:
    """BatchNorm1d 训练需要 batch>1，单样本时复制补齐。"""
    if batch["image"].shape[0] >= min_bs:
        return batch
    return {k: (v.repeat(min_bs, *([1] * (v.dim() - 1))) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()}


# ----------------------------------------------------------------------------
# 可视化数据准备（仍属输入侧：读文件、裁剪、抽稀）
# ----------------------------------------------------------------------------
def prepare_viz_data(data_dir: Path, cfg_model: dict, disp_hw: Tuple[int, int] = (1080, 1920),
                     display_points: int = 0, model_points: int = 4096,
                     seed: int = 0, layout: str = "auto",
                     sample_name: Optional[str] = None,
                     pcd_dir: Optional[Path] = None) -> dict:
    """准备可视化数据，兼容 flat 单帧与 sample_dirs 预处理样本。

    sample_dirs 模式会读取所选样本的 meta.json / image.* / radar.npy / imu.npz，
    因此可视化与训练使用同一帧、同一相机内参和同一 IMU 窗口。
    """
    data_dir = Path(data_dir)
    mc = read_model_calib(data_dir)
    meta = None
    source_dir = data_dir
    if mc is not None:
        src_K = np.asarray(mc["cam_K"], dtype=np.float64)
        T0 = np.asarray(mc["T_init"], dtype=np.float64)
        Tgt = np.asarray(mc["gt_T"], dtype=np.float64)
        src_hw = (int(mc.get("image_h", 1080)), int(mc.get("image_w", 1920)))
    else:
        samples = discover_samples(data_dir, layout)
        if sample_name:
            matches = [p for p in samples
                       if p.name == sample_name or p.parent.name == sample_name]
            if not matches:
                raise FileNotFoundError(f"未找到样本: {sample_name}")
            samples = matches
        source_dir = samples[0]
        if len(samples) > 1:
            print(f"[信息] 可视化使用样本 {source_dir}（共 {len(samples)} 个；"
                  f"可用 --sample 指定）")
        meta = read_sample_meta(source_dir)
        src_K = np.asarray(meta["cam_K"], dtype=np.float64)
        T0 = np.asarray(meta.get("T_init", np.eye(4)), dtype=np.float64)
        Tgt = np.asarray(meta.get("gt_T", T0), dtype=np.float64)
        src_hw = (int(meta.get("image_h", 1080)), int(meta.get("image_w", 1920)))

    img_path = source_dir / "0.png"
    if not img_path.exists():
        candidates = sorted(source_dir.glob("image.*"))
        if not candidates:
            raise FileNotFoundError(f"无法读取图像: {source_dir}")
        img_path = candidates[0]
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {img_path}")
    if img.shape[0] > src_hw[0]:
        img = img[:src_hw[0]]
    params = cfg_model.get("parameters", {}) or {}
    img_size = params.get("img_size", cfg_model.get("img_size"))
    if img_size is None:
        raise KeyError("可视化配置缺少 img_size（可在 parameters.img_size 中指定）")
    Hm, Wm = [int(v) for v in img_size]
    img_model = cv2.resize(img, (Wm, Hm), interpolation=cv2.INTER_AREA)
    cfg_K = params.get("cam_K", cfg_model.get("cam_K"))
    K_model = (np.asarray(cfg_K, dtype=np.float64)
               if cfg_K is not None else
               scale_intrinsics_np(src_K, src_hw, (Hm, Wm)))
    Hd, Wd = disp_hw
    img_disp = cv2.resize(img, (Wd, Hd), interpolation=cv2.INTER_AREA)
    K_disp = scale_intrinsics_np(src_K, src_hw, (Hd, Wd))

    # 显示点云优先取原始 PCD 全量（带 ring）；模型输入仍取 radar.npy。
    # sample_dirs 的 meta.json 记录 source_pc_file，据此回到采集序列取密集点。
    pcd = source_dir / "0.pcd"
    if meta is not None and meta.get("source_pc_file"):
        pcd_name = str(meta["source_pc_file"])
        sensor = str(meta.get("pointcloud_sensor") or "lidar_fairy_top")
        seq_root = source_dir.parent.parent
        candidates = []
        if pcd_dir is not None:
            candidates.append(Path(pcd_dir) / pcd_name)
        candidates.extend([
            seq_root / "output" / "lidar" / sensor / pcd_name,
            source_dir.parent / "output" / "lidar" / sensor / pcd_name,
        ])
        pcd = next((p for p in candidates if p.exists()), None)
    pts_pcd = ring_pcd = None
    if pcd is not None and pcd.exists():
        xyz_pcd, inten_pcd, ring_pcd = read_pcd(pcd, max_points=0, with_ring=True)
        pts_pcd = (xyz_pcd if inten_pcd is None
                   else np.concatenate([xyz_pcd, inten_pcd[:, None]], 1)).astype(np.float32)
    radar_path = source_dir / "radar.npy"
    pts_npy = (np.asarray(np.load(radar_path), dtype=np.float32)
               if radar_path.exists() else None)

    disp_all = pts_pcd if pts_pcd is not None else pts_npy
    if disp_all is None:
        raise FileNotFoundError(f"可视化点云缺失: {pcd} / {radar_path}")
    ring_all = ring_pcd if pts_pcd is not None else None
    model_all = pts_npy if pts_npy is not None else disp_all

    if display_points and disp_all.shape[0] > display_points:
        idx = np.random.default_rng(seed).choice(disp_all.shape[0], display_points, False)
        pts_disp, ring_disp = disp_all[idx], (ring_all[idx] if ring_all is not None else None)
    else:
        pts_disp, ring_disp = disp_all, ring_all
    if model_points and model_all.shape[0] > model_points:
        idx = np.random.default_rng(seed + 1).choice(model_all.shape[0], model_points, False)
        pts_model = model_all[idx]
    else:
        pts_model = model_all

    imu = {}
    imu_path = source_dir / "imu.npz"
    if imu_path.exists():
        with np.load(imu_path) as arr:
            for key in ("imu_seq", "imu_ts", "cam_ts"):
                if key in arr:
                    imu[key] = torch.from_numpy(np.asarray(arr[key]).copy())

    print(f"[信息] 可视化点云 {pts_disp.shape[0]} 点（来自 {'PCD' if pts_pcd is not None else 'npy'}），"
          f"模型输入 {pts_model.shape[0]} 点（来自 {'npy' if pts_npy is not None else 'PCD'}），"
          f"IMU {'已载入' if imu else '缺失'}")
    return {
        "img_model": img_model, "K_model": K_model, "pts_model": pts_model,
        "img_disp": img_disp, "K_disp": K_disp, "pts_disp": pts_disp,
        "ring_disp": ring_disp, "hw_disp": (Hd, Wd),
        "T0": T0, "Tgt": Tgt, "imu": imu,
        "sample_dir": str(source_dir), "T0_available": meta is not None and "T_init" in meta,
    }


# ----------------------------------------------------------------------------
# 原始标定 JSON → 模型格式（输入转换）
# ----------------------------------------------------------------------------
def parse_intrinsic(path: Path) -> Dict:
    d = read_json(path)
    for v in d.values():
        p = v.get("param", {})
        if "cam_K" in p:
            K = np.asarray(p["cam_K"]["data"], dtype=np.float64)
            if K.shape != (3, 3):
                raise ValueError(f"cam_K 形状应为 (3,3)，实际 {K.shape}")
            dist = np.asarray(p.get("cam_dist", {}).get("data", [[0.0] * 8]), dtype=np.float64)
            return {"cam_K": K.tolist(), "cam_dist": dist.tolist(),
                    "image_w": int(p.get("img_dist_w", 1920)),
                    "image_h": int(p.get("img_dist_h", 1080)),
                    "sensor": v.get("sensor_name", "camera_h120ua_front")}
    raise ValueError(f"未在 {path} 中找到 cam_K")


def parse_extrinsic(path: Path) -> np.ndarray:
    d = read_json(path)
    for v in d.values():
        p = v.get("param", {})
        if "sensor_calib" in p:
            T = np.asarray(p["sensor_calib"]["data"], dtype=np.float64)
            if T.shape != (4, 4):
                raise ValueError(f"sensor_calib 形状应为 (4,4)，实际 {T.shape}")
            R = T[:3, :3]
            ortho = float(np.abs(R @ R.T - np.eye(3)).max())
            det = float(np.linalg.det(R))
            print(f"外参校验: ortho_err={ortho:.3e}, det(R)={det:.6f}")
            if ortho > 1e-3 or abs(det - 1.0) > 1e-3:
                raise ValueError("外参旋转块不是合法旋转矩阵")
            if not np.allclose(T[3], [0, 0, 0, 1]):
                raise ValueError("外参最后一行应为 [0,0,0,1]")
            return T
    raise ValueError(f"未在 {path} 中找到 sensor_calib")


def _rodrigues_np(axis: np.ndarray, angle: float) -> np.ndarray:
    """numpy 版罗德里格斯：轴角 → 3x3 旋转矩阵。"""
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        axis = np.array([1.0, 0.0, 0.0])
    else:
        axis = axis / n
    kx, ky, kz = axis
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return (np.eye(3) + np.sin(angle) * K
            + (1.0 - np.cos(angle)) * (K @ K))


def sample_perturbation(rot_range: float, trans_range: float,
                        rng: np.random.Generator):
    """在 x/y/z 三个方向上**各自独立**采样有正有负的扰动。

    Returns:
        delta(4,4): 相对标签的扰动变换；rot_vec(3): 各轴旋转角(rad，带符号)；
        t(3): 各轴平移(m，带符号)。
    """
    rot_vec = rng.uniform(-abs(rot_range), abs(rot_range), size=3)
    t = rng.uniform(-abs(trans_range), abs(trans_range), size=3)
    R = _rodrigues_np(rot_vec, float(np.linalg.norm(rot_vec)))
    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3], delta[:3, 3] = R, t
    return delta, rot_vec, t


def build_init_extrinsic(gt_T: np.ndarray, seed: int,
                         rot_range: float, trans_range: float,
                         enabled: bool = True):
    """训练前扰动：在原始 JSON 标签（初始值）附近做随机扰动，得到 T_init。

    enabled=False 时 T_init = gt_T（关闭第一层扰动，用于消融对照）。
    T_init = gt_T @ ΔT；ΔT 的 3 个旋转轴与 3 个平移轴各自独立、带正负号。
    Returns:
        (T_init, perturb_info) —— perturb_info 记录各轴扰动量及开关状态。
    """
    if not enabled:
        return gt_T.copy(), {
            "enabled": False,
            "rot_vec_deg": [0.0, 0.0, 0.0],
            "trans_vec_m": [0.0, 0.0, 0.0],
        }
    rng = np.random.default_rng(seed)
    delta, rot_vec, t = sample_perturbation(rot_range, trans_range, rng)
    info = {
        "enabled": True,
        "rot_vec_deg": np.degrees(rot_vec).tolist(),
        "trans_vec_m": t.tolist(),
    }
    return gt_T @ delta, info


def convert_manual_calib(data_dir: Path, out_json: Optional[Path] = None,
                         radar_out: Optional[Path] = None,
                         camera_out: Optional[Path] = None,
                         to_png: bool = False, max_points: int = 0,
                         no_pcd: bool = False,
                         intrinsic_name: str = INTRINSIC_FILE,
                         extrinsic_name: str = EXTRINSIC_FILE,
                         seed: int = 0, rot_range: float = 0.2,
                         trans_range: float = 0.5,
                         perturb_enabled: bool = True) -> None:
    data_dir = Path(data_dir)
    intr = parse_intrinsic(data_dir / intrinsic_name)
    gt_T = parse_extrinsic(data_dir / extrinsic_name)   # 原始 JSON = 标签
    T_init, perturb_info = build_init_extrinsic(
        gt_T, seed, rot_range, trans_range, enabled=perturb_enabled
    )
    print(f"外参角色: gt_T = 原始 JSON 标签; T_init = "
          f"{'标签附近扰动' if perturb_enabled else '标签原值（第一层扰动关闭）'} (seed={seed})")
    if perturb_enabled:
        print(f"扰动参数: 各旋转轴 ±{rot_range} rad, 各平移轴 ±{trans_range} m")
        print(f"各轴扰动(度): {perturb_info['rot_vec_deg']}, 各轴平移(m): {perturb_info['trans_vec_m']}")
    print(f"T_init == gt_T ? {np.allclose(T_init, gt_T)}")
    img_path = data_dir / "0.png"
    if img_path.exists():
        fmt = detect_image_format(img_path)
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        print(f"图像: {img_path.name} 实际格式={fmt} 尺寸={img.shape[1]}x{img.shape[0]} "
              f"(内参声明 {intr['image_w']}x{intr['image_h']})")
        if (img.shape[1], img.shape[0]) != (intr["image_w"], intr["image_h"]):
            print("[警告] 图像尺寸与内参声明不一致：请裁剪/缩放图像并同步缩放 cam_K。")
        if to_png and fmt == "JPEG":
            cv2.imwrite(str(data_dir / "0_converted.png"), img)
            print(f"已写出真正 PNG: {data_dir / '0_converted.png'}")
    result = {
        "cam_K": intr["cam_K"], "cam_dist": intr["cam_dist"],
        "image_h": intr["image_h"], "image_w": intr["image_w"],
        "cam_sensor": intr["sensor"],
        "T_init": T_init.tolist(), "gt_T": gt_T.tolist(),
        "_source": {
            "intrinsic": intrinsic_name, "extrinsic": extrinsic_name,
            "extrinsic_convention": "source_sensor -> camera (P_camera = T @ P_source)",
            "gt_T_role": "label from original JSON",
            "T_init_role": (f"label-perturbed (seed={seed}, rot_range=±{rot_range}, "
                            f"trans_range=±{trans_range})" if perturb_enabled
                            else "copy_label (convert perturb disabled)"),
            "perturbation": perturb_info,
        },
        "_warning": ["源 PCD 为 LiDAR，不是毫米波雷达；转换仅解决格式。",
                     "gt_T 为 LiDAR->相机标签；T_init 为该标签附近的随机扰动。",
                     "换 seed 或调整 rot_range/trans_range 可避免每次得到相同扰动。"],
    }
    out_json = out_json or data_dir / "model_calib.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"已写出内外参: {out_json}")
    if no_pcd:
        return
    pcd = data_dir / "0.pcd"
    if not pcd.exists():
        return
    pts, intensity = read_pcd(pcd, max_points=max_points)
    radar_out = radar_out or data_dir / "radar.npy"
    camera_out = camera_out or data_dir / "radar_camera.npy"
    arr = pts if intensity is None else np.concatenate([pts, intensity[:, None]], 1)
    np.save(radar_out, arr.astype(np.float32))
    cam = transform_points(pts, gt_T)   # 相机系点云用标签外参生成
    np.save(camera_out, (cam if intensity is None
                         else np.concatenate([cam, intensity[:, None]], 1)).astype(np.float32))
    print(f"已写出: {radar_out} / {camera_out} ({arr.shape[0]} 点)")


def _cli():
    ap = argparse.ArgumentParser(description="manual_calib 输入格式转换")
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent.parent / "manual_calib"))
    ap.add_argument("--out", default=None); ap.add_argument("--radar-out", default=None)
    ap.add_argument("--camera-out", default=None)
    ap.add_argument("--to-png", action="store_true")
    ap.add_argument("--max-points", type=int, default=0)
    ap.add_argument("--no-pcd", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rot-range", type=float, default=0.2)
    ap.add_argument("--trans-range", type=float, default=0.5)
    ap.add_argument("--no-perturb", action="store_true",
                    help="关闭训练前扰动，T_init=gt_T")
    a = ap.parse_args()
    convert_manual_calib(Path(a.data_dir), a.out, a.radar_out, a.camera_out,
                         a.to_png, a.max_points, a.no_pcd,
                         seed=a.seed, rot_range=a.rot_range,
                         trans_range=a.trans_range,
                         perturb_enabled=not a.no_perturb)


if __name__ == "__main__":
    _cli()
