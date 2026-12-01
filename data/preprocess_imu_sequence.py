"""Prepare timestamp-synchronized camera/LiDAR/IMU samples for RC-AutoCalib."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from yololite.data.rc_autocalib_io import build_init_extrinsic, read_cam_K, read_json, read_pcd, transform_points
from train.ourscalib_extri import compute_relative_pose


def timestamp_seconds(path: Path) -> float:
    """Convert a 13-digit millisecond filename stem to seconds."""
    try:
        stamp_ms = int(path.stem)
    except ValueError as exc:
        raise ValueError(f"文件名不是毫秒时间戳: {path.name}") from exc
    if len(path.stem) != 13:
        raise ValueError(f"期望 13 位毫秒时间戳文件名: {path.name}")
    return stamp_ms / 1000.0


def load_imu_records(imu_dir: Path, valid_status: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    timestamps, measurements = [], []
    status_counts: Dict[str, int] = {}
    for path in sorted(imu_dir.glob("*.json"), key=lambda item: int(item.stem)):
        record = read_json(path)
        status = int(record.get("imu_status", -1))
        status_counts[str(status)] = status_counts.get(str(status), 0) + 1
        if status != valid_status:
            continue
        try:
            gyro = record["gyro"]
            accel = record["acc"]
            sample = [gyro[axis] for axis in ("x", "y", "z")] + [
                accel[axis] for axis in ("x", "y", "z")
            ]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"IMU 字段不完整: {path}") from exc
        timestamps.append(timestamp_seconds(path))
        measurements.append(sample)
    if len(timestamps) < 2:
        raise ValueError(f"有效 IMU 样本不足: {imu_dir} (status={valid_status})")
    imu_ts = np.asarray(timestamps, dtype=np.float64)
    imu_seq = np.asarray(measurements, dtype=np.float32)
    order = np.argsort(imu_ts)
    imu_ts, imu_seq = imu_ts[order], imu_seq[order]
    if np.any(np.diff(imu_ts) <= 0):
        raise ValueError("IMU 文件时间戳重复或非单调")
    return imu_ts, imu_seq, status_counts


def interpolate_imu_window(imu_ts: np.ndarray, imu_seq: np.ndarray,
                           end_time: float, window_sec: float,
                           sample_count: int) -> Tuple[np.ndarray, np.ndarray]:
    start_time = end_time - window_sec
    if start_time < imu_ts[0] or end_time > imu_ts[-1]:
        raise ValueError("IMU 序列未完整覆盖窗口")
    grid = np.linspace(start_time, end_time, sample_count, dtype=np.float64)
    sequence = np.stack([
        np.interp(grid, imu_ts, imu_seq[:, channel])
        for channel in range(imu_seq.shape[1])
    ], axis=-1).astype(np.float32)
    return sequence, grid


def load_lidar_to_camera(calibration_dir: Path, camera_name: str,
                         lidar_name: str) -> np.ndarray:
    poses_path = calibration_dir / "extrinsics.json"
    poses = read_json(poses_path)
    if camera_name not in poses or lidar_name not in poses:
        raise KeyError(f"{poses_path} 必须同时包含 {camera_name} 和 {lidar_name}")
    rotation, translation = compute_relative_pose(poses[camera_name], poses[lidar_name])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64)

    saved_path = calibration_dir / f"{lidar_name}-to-{camera_name}-extrinsic.json"
    if saved_path.exists():
        saved = read_json(saved_path)
        saved_transform = np.asarray(next(iter(saved.values()))["param"]["sensor_calib"]["data"],
                                     dtype=np.float64)
        if not np.allclose(transform, saved_transform, atol=1e-6):
            raise ValueError("extrinsics.json 推导结果与现有 4x4 外参文件不一致")
    return transform


def match_nearest_unique(anchor_times: List[float], candidate_times: List[float],
                         max_delta_sec: float) -> List[Tuple[int, int, float]]:
    matches = []
    used = set()
    for anchor_index, anchor in enumerate(anchor_times):
        available = [i for i in range(len(candidate_times)) if i not in used]
        if not available:
            continue
        candidate_index = min(available, key=lambda i: abs(candidate_times[i] - anchor))
        delta = abs(candidate_times[candidate_index] - anchor)
        if delta <= max_delta_sec:
            used.add(candidate_index)
            matches.append((anchor_index, candidate_index, delta))
    return matches


def preprocess(args: argparse.Namespace) -> dict:
    sequence_dir = args.sequence_dir.resolve()
    output_dir = args.output_dir.resolve()
    calibration_dir = args.calibration_dir.resolve()
    camera_dir = sequence_dir / "output" / "camera" / args.camera_name
    lidar_dir = sequence_dir / "output" / "lidar" / args.lidar_name
    imu_dir = sequence_dir / "output" / "imu"
    for required in (camera_dir, lidar_dir, imu_dir):
        if not required.is_dir():
            raise FileNotFoundError(f"传感器目录不存在: {required}")

    camera_files = sorted(camera_dir.glob("*.jpeg"), key=lambda item: int(item.stem))
    lidar_files = sorted(lidar_dir.glob("*.pcd"), key=lambda item: int(item.stem))
    if not camera_files or not lidar_files:
        raise FileNotFoundError("相机 JPEG 或 LiDAR PCD 文件为空")
    camera_times = [timestamp_seconds(path) for path in camera_files]
    lidar_times = [timestamp_seconds(path) for path in lidar_files]
    matches = match_nearest_unique(camera_times, lidar_times, args.max_sync_delta_ms / 1000.0)

    imu_ts, imu_seq, status_counts = load_imu_records(imu_dir, args.valid_imu_status)
    cam_K = read_cam_K(calibration_dir)
    T_lidar_to_camera = load_lidar_to_camera(
        calibration_dir, args.camera_name, args.lidar_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    manifest = {
        "sequence": sequence_dir.name,
        "camera_sensor": args.camera_name,
        "pointcloud_sensor": args.lidar_name,
        "pointcloud_kind": "lidar",
        "imu_sensor": "imu",
        "time_unit_source": "13-digit filename milliseconds",
        "time_unit_model": "seconds",
        "imu_channel_order": ["wx", "wy", "wz", "ax", "ay", "az"],
        "imu_valid_status": args.valid_imu_status,
        "imu_status_counts": status_counts,
        "imu_window_sec": args.imu_window_sec,
        "imu_samples_per_window": args.imu_samples,
        "point_ts_available": False,
        "motion_compensation": "frame_or_constant_velocity_fallback",
        "lio_backend": None,
        "ba_backend": None,
        "gravity_axis": args.gravity_axis,
        "gravity_sign": args.gravity_sign,
        "T_camera_lidar": T_lidar_to_camera.tolist(),
        "matched_count": 0,
        "skipped": [],
        "samples": [],
    }
    lidar_cache = {}
    for camera_index, lidar_index, sync_delta in matches:
        image_path = camera_files[camera_index]
        lidar_path = lidar_files[lidar_index]
        cam_time = camera_times[camera_index]
        sample_name = image_path.stem
        sample_dir = output_dir / sample_name
        try:
            frame_imu, frame_imu_ts = interpolate_imu_window(
                imu_ts, imu_seq, cam_time, args.imu_window_sec, args.imu_samples
            )
        except ValueError as exc:
            manifest["skipped"].append({"sample": sample_name, "reason": str(exc)})
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            manifest["skipped"].append({"sample": sample_name, "reason": "image_read_failed"})
            continue
        if args.crop_height > 0:
            if image.shape[0] < args.crop_height:
                manifest["skipped"].append({"sample": sample_name,
                                            "reason": "image_shorter_than_crop_height"})
                continue
            image = image[:args.crop_height]
        if sample_name not in lidar_cache:
            points, intensity = read_pcd(lidar_path, args.max_points, args.seed)
            if intensity is not None:
                points = np.concatenate((points, intensity[:, None]), axis=1)
            lidar_cache[sample_name] = np.asarray(points, dtype=np.float32)
        source_points = lidar_cache[sample_name]
        gt_T = T_lidar_to_camera
        T_init, perturb = build_init_extrinsic(
            gt_T, int(rng.integers(0, 2**31 - 1)), args.init_rot_range,
            args.init_trans_range, enabled=(args.init_rot_range > 0 or args.init_trans_range > 0),
        )
        sample_dir.mkdir(parents=True, exist_ok=True)
        output_image = sample_dir / "image.jpg"
        if not cv2.imwrite(str(output_image), image):
            raise OSError(f"无法写入图像: {output_image}")
        np.save(sample_dir / "radar.npy", source_points)
        camera_points = transform_points(source_points[:, :3], gt_T).astype(np.float32)
        np.save(sample_dir / "lidar.npy", camera_points)
        np.savez_compressed(sample_dir / "imu.npz", imu_seq=frame_imu,
                            imu_ts=frame_imu_ts, cam_ts=np.asarray([cam_time], dtype=np.float64))
        meta = {
            "cam_K": cam_K.tolist(),
            "image_h": int(image.shape[0]), "image_w": int(image.shape[1]),
            "T_init": T_init.tolist(), "gt_T": gt_T.tolist(),
            "cam_ts": cam_time, "lidar_ts": lidar_times[lidar_index],
            "imu_ts_start": float(frame_imu_ts[0]), "imu_ts_end": float(frame_imu_ts[-1]),
            "source_pc_file": lidar_path.name,
            "pointcloud_sensor": args.lidar_name,
            "pointcloud_kind": "lidar",
            "extrinsic_direction": f"{args.lidar_name}->camera:{args.camera_name}",
            "sync_delta_ms": sync_delta * 1000.0,
            "imu_interpolated": True,
            "point_ts_available": False,
            "motion_compensation_mode": "frame_fallback",
            "perturbation": perturb,
        }
        (sample_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest["matched_count"] += 1
        manifest["samples"].append(sample_name)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="同步 H120 图像、LiDAR 和 IMU 并生成训练样本")
    parser.add_argument("--sequence-dir", type=Path, required=True,
                        help="包含 output/camera、output/lidar、output/imu 的序列目录")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="预处理样本输出目录，将在目录下创建时间戳样本子目录")
    parser.add_argument("--calibration-dir", type=Path, default=project_root / "train",
                        help="包含 intrinsics JSON 和 extrinsics.json 的目录")
    parser.add_argument("--camera-name", default="camera_h120ua_front")
    parser.add_argument("--lidar-name", default="lidar_fairy_top")
    parser.add_argument("--max-sync-delta-ms", type=float, default=50.0)
    parser.add_argument("--valid-imu-status", type=int, default=17)
    parser.add_argument("--imu-window-sec", type=float, default=0.5)
    parser.add_argument("--imu-samples", type=int, default=11)
    parser.add_argument("--gravity-axis", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--gravity-sign", type=float, choices=(-1.0, 1.0), default=-1.0)
    parser.add_argument("--crop-height", type=int, default=1080)
    parser.add_argument("--max-points", type=int, default=4096,
                        help="每帧 LiDAR 最大点数，0 表示不抽样")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-rot-range", type=float, default=0.05,
                        help="训练初值各轴随机旋转扰动范围，单位 rad；设 0 关闭")
    parser.add_argument("--init-trans-range", type=float, default=0.1,
                        help="训练初值各轴随机平移扰动范围，单位 m；设 0 关闭")
    args = parser.parse_args()
    if args.imu_window_sec <= 0 or args.imu_samples < 2:
        parser.error("IMU 窗口必须大于 0，且至少采样 2 个点")
    return args


if __name__ == "__main__":
    options = parse_args()
    summary = preprocess(options)
    print(json.dumps({key: summary[key] for key in ("matched_count", "skipped", "imu_status_counts")},
                     ensure_ascii=False, indent=2))
