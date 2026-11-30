# -*- coding: utf-8 -*-
"""RC-AutoCalib 训练入口（YOLO 风格）。

目录结构：
  runs/calib/exp/
    train.log          终端 + 文件双端日志
    results.csv        每步指标
    summary.txt        训练后指标摘要
    weights/init.pt    训练前权重
    weights/last.pt    训练后权重
    vis/               自动串联的可视化对比图与 metrics.json

输入读取全部来自 data/，日志与可视化全部来自 utils/，本文件只做编排。
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from yololite.data import (
    CalibInputConfig,
    build_dataset_batch,
    build_smoke_batch,
    ensure_minibatch,
    find_dataset_samples,
    prepare_viz_data,
    read_cam_K,
    read_json,
    read_model_calib,
    scale_intrinsics_np,
)
from yololite.nn import build_rc_autocalib_model
from yololite.utils.calib_logger import CalibLogger, write_summary
from yololite.utils.calib_visualization import run_visualization
from yololite.utils.files import increment_path


def load_state(path):
    p = Path(path)
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)


def build_model_cfg(args, K0: np.ndarray) -> dict:
    return dict(
        C=64, hidden=64, d_k=32, mlp_hidden=64, d_desc=32, r=4,
        img_size=(args.img_h, args.img_w), bev_size=tuple(args.bev_size),
        cam_K=K0.tolist(),
        bev_resolution=args.bev_resolution, bev_origin=(0.0, 0.0),
        ground_offset=0.0, pseudo_stride=4,
        fv_max_tokens=args.fv_max_tokens, bev_max_tokens=0,
        pretrained_semantic=False, share_backbone=False,
        use_3d_matcher=args.use_lidar_gt, N=3, beta=0.1, lam=0.75,
    )


def resolve_intrinsics(args):
    data_dir = Path(args.data_dir)
    if args.mode == "smoke":
        mc = read_model_calib(data_dir)
        if mc is not None:
            K = np.asarray(mc["cam_K"], dtype=np.float64)
            src_hw = (int(mc.get("image_h", 1080)), int(mc.get("image_w", 1920)))
        else:
            K = read_cam_K(data_dir)
            src_hw = (args.crop_h if args.crop_h else 1080, 1920)
    else:
        samples = find_dataset_samples(data_dir)
        meta = read_json(samples[0] / "meta.json")
        K = np.asarray(meta["cam_K"], dtype=np.float64)
        src_hw = (int(meta.get("image_h", 1080)), int(meta.get("image_w", 1920)))
    return scale_intrinsics_np(K, src_hw, (args.img_h, args.img_w))


def main() -> None:
    ap = argparse.ArgumentParser(description="RC-AutoCalib 训练（YOLO 风格输出）")
    ap.add_argument("--mode", choices=("smoke", "dataset"), default="smoke")
    ap.add_argument("--data-dir", default=str(Path(__file__).parent / "manual_calib"))
    ap.add_argument("--project", default=str(Path(__file__).parent / "runs" / "calib"))
    ap.add_argument("--name", default="exp")
    ap.add_argument("--exist-ok", action="store_true")
    ap.add_argument("--out", default=None, help="覆盖 last.pt 保存路径")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-h", type=int, default=256)
    ap.add_argument("--img-w", type=int, default=456)
    ap.add_argument("--crop-h", type=int, default=1080)
    ap.add_argument("--max-points", type=int, default=4096)
    ap.add_argument("--bev-size", type=int, nargs=2, default=(200, 200))
    ap.add_argument("--bev-resolution", type=float, default=0.8)
    ap.add_argument("--fv-max-tokens", type=int, default=512)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-lidar-gt", dest="use_lidar_gt", action="store_false")
    ap.set_defaults(use_lidar_gt=True)
    ap.add_argument("--no-visualize", action="store_true", help="训练后不自动可视化")
    ap.add_argument("--disp-h", type=int, default=1080)
    ap.add_argument("--disp-w", type=int, default=1920)
    ap.add_argument("--display-points", type=int, default=0)
    ap.add_argument("--model-points", type=int, default=4096)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    run_dir = increment_path(Path(args.project) / args.name,
                             exist_ok=args.exist_ok, mkdir=True)
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    last_path = Path(args.out) if args.out else weights_dir / "last.pt"
    last_path.parent.mkdir(parents=True, exist_ok=True)
    init_path = last_path.parent / "init.pt"

    log = CalibLogger(run_dir)
    log.info(f"run dir: {run_dir}")
    log.info(f"mode={args.mode} device={device} steps={args.steps} lr={args.lr} seed={args.seed}")
    if args.mode == "smoke":
        log.warning("smoke 模式：LiDAR 冒充雷达，loss 仅用于验证管线。")

    K0 = resolve_intrinsics(args)
    cfg = build_model_cfg(args, K0)
    model = build_rc_autocalib_model(cfg).to(device).train()
    torch.save({"model": model.state_dict(), "cfg": cfg}, init_path)
    log.info(f"saved initial weights: {init_path}")

    input_cfg = CalibInputConfig(
        data_dir=Path(args.data_dir), img_h=args.img_h, img_w=args.img_w,
        crop_h=args.crop_h, max_points=args.max_points, seed=args.seed,
        use_lidar_gt=args.use_lidar_gt,
    )
    samples = find_dataset_samples(Path(args.data_dir)) if args.mode == "dataset" else []
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)

    for step in range(args.steps):
        t0 = time.time()
        if args.mode == "smoke":
            batch = build_smoke_batch(input_cfg)
        else:
            dirs = [samples[(step + k) % len(samples)] for k in range(min(2, len(samples)))]
            batch = build_dataset_batch(input_cfg, dirs)
        batch = ensure_minibatch({k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                                  for k, v in batch.items()})
        optimizer.zero_grad(set_to_none=True)
        out = model(batch["image"], batch["radar"], batch["T_init"],
                    batch.get("lidar"), batch["gt_T"])
        loss = out["loss"]
        loss.backward()
        optimizer.step()
        log.metric(step + 1, loss=loss.item(), loss_calib=out["loss_calib"].item(),
                   loss_matching=out["loss_matching"].item(), dt=time.time() - t0)

    torch.save({"model": model.state_dict(), "cfg": cfg, "steps": args.steps}, last_path)
    log.info(f"saved trained weights: {last_path}")

    if not args.no_visualize:
        try:
            state_init = load_state(init_path)
            model_before = build_rc_autocalib_model(cfg).to(device).eval()
            model_before.load_state_dict(state_init["model"], strict=True)
            model_after = build_rc_autocalib_model(cfg).to(device).eval()
            model_after.load_state_dict(load_state(last_path)["model"], strict=True)
            data = prepare_viz_data(
                Path(args.data_dir), cfg,
                disp_hw=(args.disp_h, args.disp_w),
                display_points=args.display_points,
                model_points=args.model_points,
                seed=args.seed,
            )
            metrics = run_visualization(model_before, model_after, data,
                                        run_dir / "vis", device)
            write_summary(metrics, run_dir)
            log.info(f"visualization: {run_dir / 'vis'}")
            log.info(f"rot err(before/after)={metrics['rot_before_vs_gt_deg']:.3f}/"
                     f"{metrics['rot_after_vs_gt_deg']:.3f} deg, "
                     f"trans err={metrics['trans_before_vs_gt_m']:.3f}/"
                     f"{metrics['trans_after_vs_gt_m']:.3f} m")
        except Exception as e:
            log.warning(f"自动可视化跳过: {e}")

    log.info("done.")
    log.close()


if __name__ == "__main__":
    main()
