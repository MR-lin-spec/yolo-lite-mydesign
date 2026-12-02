# -*- coding: utf-8 -*-
"""RC-AutoCalib 训练入口（YAML 驱动 + YOLO 风格输出）。

默认配置：yololite/cfg/rc_autocalib_experiment.yaml
  python yololite/main.py -c yololite/cfg/rc_autocalib_experiment.yaml
  python yololite/main.py --data-dir yololite/train --mode dataset --steps 20

CLI 显式参数优先于 YAML；未传参数全部取自 YAML。
输入来自 data/，日志与可视化来自 utils/，本文件只做编排。
"""

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from yololite.data import (
    CalibInputConfig,
    build_dataset_batch,
    build_smoke_batch,
    discover_samples,
    ensure_minibatch,
    read_cam_K,
    read_model_calib,
    read_sample_meta,
    prepare_viz_data,
    scale_intrinsics_np,
)
from yololite.nn import build_rc_autocalib_model
from yololite.utils.calib_config import apply_cli, load_yaml, merge_sections, resolve_path
from yololite.utils.calib_logger import CalibLogger, write_summary
from yololite.utils.calib_visualization import run_visualization
from yololite.utils.files import increment_path

ROOT = Path(__file__).resolve().parent
DEFAULT_CFG = ROOT / "cfg" / "rc_autocalib_experiment.yaml"


def load_state(path):
    p = Path(path)
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)


def load_options(argv=None):
    ap = argparse.ArgumentParser(description="RC-AutoCalib 训练（YAML 驱动）")
    ap.add_argument("--config", "-c", default=str(DEFAULT_CFG),
                    help="YAML 配置文件路径")

    def add(*a, **kw):
        kw.setdefault("default", argparse.SUPPRESS)
        ap.add_argument(*a, **kw)

    add("--mode", choices=("smoke", "dataset"))
    add("--data-dir")
    add("--project")
    add("--name")
    add("--out")
    add("--exist-ok", action="store_true")
    add("--epochs", type=int)
    add("--steps", type=int, help="最大迭代次数上限；0 表示按 epochs 跑满")
    add("--batch-size", type=int)
    add("--lr", type=float)
    add("--img-h", type=int)
    add("--img-w", type=int)
    add("--crop-h", type=int)
    add("--max-points", type=int)
    add("--bev-size", type=int, nargs=2)
    add("--bev-resolution", type=float)
    add("--fv-max-tokens", type=int)
    add("--device", choices=("auto", "cpu", "cuda"))
    add("--seed", type=int)
    add("--layout", choices=("auto", "flat", "sample_dirs"))
    add("--image-name")
    add("--radar-name")
    add("--calib-name")
    add("--no-lidar-gt", dest="use_lidar_gt", action="store_false")
    add("--no-train-perturb", dest="perturb_enabled", action="store_false",
        help="关闭训练期 DataTransform 的第二层扰动")
    add("--no-visualize", dest="visualize", action="store_false")
    add("--disp-h", type=int)
    add("--disp-w", type=int)
    add("--display-points", type=int)
    add("--model-points", type=int)
    add("--model-config", help="RC-AutoCalib 分层结构/超参 YAML")
    add("--clip-len", type=int, help="按时间戳排序后的序列采样长度")
    add("--viz-sample", help="自动可视化使用的 sample_dirs 样本名")
    add("--pcd-dir", help="自动可视化使用的原始 PCD 目录")
    a = ap.parse_args(argv)
    cli_keys = {k for k, v in vars(a).items()
                if v is not argparse.SUPPRESS and k != "config"}

    cfg_yaml = load_yaml(a.config)
    model_cfg_path = None
    if "model_config" in cli_keys:
        model_cfg_path = resolve_path(a.model_config, ROOT)
        model_cfg_yaml = load_yaml(model_cfg_path)
        cfg_yaml = dict(cfg_yaml)
        for section in ("train", "data", "perturb"):
            if section in model_cfg_yaml:
                cfg_yaml[section] = {**(cfg_yaml.get(section) or {}),
                                     **(model_cfg_yaml[section] or {})}
    merged = merge_sections(cfg_yaml, "train", "data")
    # 与 convert_manual_calib.py 共用 perturb 段（训练期第二层扰动）
    p_sec = cfg_yaml.get("perturb", {}) or {}
    merged["perturb_enabled"] = bool(p_sec.get("train_enabled",
                                               p_sec.get("enabled", False)))
    merged["perturb_seed"] = int(p_sec.get("seed", 0))
    merged["perturb_rot_range"] = float(p_sec.get("rot_range", 0.0))
    merged["perturb_trans_range"] = float(p_sec.get("trans_range", 0.0))
    merged["perturb_log_enabled"] = bool(p_sec.get("log_enabled", True))
    opts = apply_cli(merged, a)
    opts.setdefault("out", None)
    opts.setdefault("epochs", 20)
    opts.setdefault("steps", 0)
    opts.setdefault("batch_size", 2)
    opts.setdefault("model_config", "")
    opts.setdefault("clip_len", 1)
    opts.setdefault("viz_sample", None)
    opts.setdefault("pcd_dir", None)
    if model_cfg_path is not None:
        opts["model_config"] = str(model_cfg_path)
    opts["_cli_keys"] = sorted(cli_keys)
    opts["data_dir"] = str(resolve_path(opts.get("data_dir", ROOT / "manual_calib"), ROOT.parent))
    opts["project"] = str(resolve_path(opts.get("project", ROOT / "runs" / "calib"), ROOT.parent))
    if opts["out"]:
        opts["out"] = str(resolve_path(opts["out"], ROOT.parent))
    return SimpleNamespace(**opts)


def resolve_intrinsics(o):
    data_dir = Path(o.data_dir)
    if o.mode == "smoke":
        mc = read_model_calib(data_dir)
        if mc is not None:
            K = np.asarray(mc["cam_K"], dtype=np.float64)
            src_hw = (int(mc.get("image_h", 1080)), int(mc.get("image_w", 1920)))
        else:
            K = read_cam_K(data_dir)
            src_hw = (o.crop_h if o.crop_h else 1080, 1920)
    else:
        samples = discover_samples(data_dir, o.layout, o.calib_name)
        meta = read_sample_meta(samples[0], o.calib_name)
        K = np.asarray(meta["cam_K"], dtype=np.float64)
        src_hw = (int(meta.get("image_h", 1080)), int(meta.get("image_w", 1920)))
    return scale_intrinsics_np(K, src_hw, (o.img_h, o.img_w))


def build_model_cfg(o, K0):
    return dict(
        C=64, hidden=64, d_k=32, mlp_hidden=64, d_desc=32, r=4,
        img_size=(o.img_h, o.img_w), bev_size=tuple(o.bev_size), cam_K=K0.tolist(),
        bev_resolution=o.bev_resolution, bev_origin=(0.0, 0.0),
        ground_offset=0.0, pseudo_stride=4,
        fv_max_tokens=o.fv_max_tokens, bev_max_tokens=0,
        pretrained_semantic=False, share_backbone=False,
        use_3d_matcher=o.use_lidar_gt, N=3, beta=0.1, lam=0.75,
        perturb_enabled=o.perturb_enabled, perturb_seed=o.perturb_seed,
        perturb_rot_range=o.perturb_rot_range,
        perturb_trans_range=o.perturb_trans_range,
        use_imu_prior=True,
        preprocess={
            "time_sync_aligner": {"enabled": True,
                                  "args": {"max_offset": 0.05,
                                           "clock_offset_init": 0.0}},
            "imu_preintegrator": {"enabled": True,
                                  "args": {"gravity": 9.81, "gravity_axis": 1,
                                           "gravity_sign": -1.0,
                                           "max_preint_sec": 0.5}},
        },
        perception={
            "sliding_window_buffer": {"enabled": True, "args": {"max_frames": 20}},
            "observability_assessor": {"enabled": True,
                                       "args": {"min_rot_excitation": 0.2,
                                                "min_trans_excitation": 0.5,
                                                "min_match_inlier_ratio": 0.3,
                                                "max_cond_number": 10000.0,
                                                "min_keyframes": 5}},
            "motion_compensator": {"enabled": True,
                                   "args": {"mode": "frame",
                                            "use_constant_velocity_fallback": True}},
        },
    )


def main(argv=None) -> None:
    o = load_options(argv)
    torch.manual_seed(o.seed)
    np.random.seed(o.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if o.device == "auto" else o.device
    run_dir = increment_path(Path(o.project) / o.name, exist_ok=o.exist_ok, mkdir=True)
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    last_path = Path(o.out) if o.out else weights_dir / "last.pt"
    last_path.parent.mkdir(parents=True, exist_ok=True)
    init_path = last_path.parent / "init.pt"

    log = CalibLogger(run_dir)
    log.info(f"config: {DEFAULT_CFG} (CLI overrides applied)")
    log.info(f"model config: {o.model_config or 'built-in runtime dict'}")
    log.info(f"run dir: {run_dir}")
    log.info(f"mode={o.mode} layout={o.layout} data_dir={o.data_dir} "
             f"device={device} epochs={o.epochs} batch_size={o.batch_size} "
             f"max_steps={o.steps or 'unlimited'} lr={o.lr} seed={o.seed}")
    log.info(f"perturb: train={'on' if o.perturb_enabled else 'off'} "
             f"log={'on' if o.perturb_log_enabled else 'off'} "
             f"(seed={o.perturb_seed}, rot_range={o.perturb_rot_range}, "
             f"trans_range={o.perturb_trans_range})")
    if o.mode == "smoke":
        log.warning("smoke 模式：LiDAR 冒充雷达，loss 仅用于验证管线。")

    K0 = resolve_intrinsics(o)
    cfg = build_model_cfg(o, K0)
    if o.model_config:
        cfg = load_yaml(resolve_path(o.model_config, ROOT))
        yaml_params = cfg.setdefault("parameters", {})
        cli_keys = set(getattr(o, "_cli_keys", []))
        runtime_params = {
            "img_size": [int(o.img_h), int(o.img_w)],
            "bev_size": [int(v) for v in o.bev_size],
            "cam_K": K0.tolist(),
            "bev_resolution": o.bev_resolution,
            "fv_max_tokens": int(o.fv_max_tokens),
            "use_3d_matcher": bool(o.use_lidar_gt),
            "perturb_enabled": bool(o.perturb_enabled),
            "perturb_seed": int(o.perturb_seed),
            "perturb_rot_range": float(o.perturb_rot_range),
            "perturb_trans_range": float(o.perturb_trans_range),
        }
        param_cli_sources = {
            "img_size": {"img_h", "img_w"},
            "bev_size": {"bev_size"},
            "bev_resolution": {"bev_resolution"},
            "fv_max_tokens": {"fv_max_tokens"},
            "use_3d_matcher": {"use_lidar_gt"},
            "perturb_enabled": {"perturb_enabled"},
            "perturb_seed": {"perturb_seed"},
            "perturb_rot_range": {"perturb_rot_range"},
            "perturb_trans_range": {"perturb_trans_range"},
        }
        for key, value in runtime_params.items():
            forced_by_cli = bool(param_cli_sources.get(key, set()) & cli_keys)
            if key == "cam_K" and "cam_K" in yaml_params:
                continue
            if forced_by_cli or key not in yaml_params:
                yaml_params[key] = value
    model = build_rc_autocalib_model(cfg).to(device).train()
    torch.save({"model": model.state_dict(), "cfg": cfg}, init_path)
    log.info(f"saved initial weights: {init_path}")

    input_cfg = CalibInputConfig(
        data_dir=Path(o.data_dir), img_h=o.img_h, img_w=o.img_w,
        crop_h=o.crop_h, max_points=o.max_points, seed=o.seed,
        use_lidar_gt=o.use_lidar_gt, layout=o.layout,
        image_name=o.image_name, radar_name=o.radar_name, calib_name=o.calib_name,
    )
    samples = discover_samples(Path(o.data_dir), o.layout, o.calib_name) \
        if o.mode == "dataset" else []
    log.info(f"discovered {len(samples)} sample(s)")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=o.lr)

    max_steps = o.steps if o.steps > 0 else None
    global_step = 0
    stop = False
    for epoch in range(1, o.epochs + 1):
        epoch_start = time.time()
        epoch_loss = defaultdict(float)
        fallback_counts = Counter()
        fallback_reasons = {}
        init_counts = Counter()
        refiner_counts = Counter()
        init_sources = Counter()
        perturb_enabled_count = 0
        imu_used_count = 0
        imu_prior_active_count = 0
        t_final_none_count = 0
        batch_count = 0

        if o.mode == "smoke":
            epoch_batches = [None]
        else:
            bs = max(1, o.clip_len if o.clip_len > 1 else o.batch_size)
            if o.clip_len > 1:
                def stamp(path):
                    npz = Path(path) / "imu.npz"
                    if npz.exists():
                        with np.load(npz) as data:
                            return float(np.asarray(data["cam_ts"]).reshape(-1)[0])
                    return 0.0
                samples = sorted(samples, key=stamp)
            epoch_batches = [samples[i:i + bs] for i in range(0, len(samples), bs)]

        for batch_index, batch_dirs in enumerate(epoch_batches):
            if max_steps is not None and global_step >= max_steps:
                stop = True
                break
            if o.mode == "smoke":
                batch = build_smoke_batch(input_cfg)
            else:
                batch = build_dataset_batch(input_cfg, batch_dirs)
            batch = ensure_minibatch({k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                                      for k, v in batch.items()})
            optimizer.zero_grad(set_to_none=True)
            out = model(batch["image"], batch["radar"], batch["T_init"],
                        batch.get("lidar"), batch["gt_T"],
                        imu_seq=batch.get("imu_seq"), imu_ts=batch.get("imu_ts"),
                        cam_ts=batch.get("cam_ts"),
                        frame_idx=batch_index * max(1, o.clip_len if o.clip_len > 1 else o.batch_size))
            loss = out["loss"]
            loss.backward()
            optimizer.step()
            global_step += 1
            batch_count += 1

            epoch_loss["loss"] += float(loss.item())
            for key in ("loss_calib", "loss_matching", "loss_smooth",
                        "loss_init", "loss_obs", "loss_deskew"):
                value = out.get(key, loss.new_zeros(()))
                epoch_loss[key] += float(value.item())
            epoch_loss["can_output"] += float(out["can_output"].float().mean().item())

            init_status = str((out.get("init_out") or {}).get("init_status", "none"))
            refiner_status = str((out.get("refiner_out") or {}).get("refiner_status", "none"))
            init_counts[init_status] += 1
            refiner_counts[refiner_status] += 1
            init_sources[str(out.get("init_source", "unknown"))] += 1
            imu_used_count += int(bool(out.get("imu_used", False)))
            imu_prior_active_count += int(bool(out.get("imu_prior_active", False)))
            t_final_none_count += int(out.get("T_final") is None)

            for fallback in out.get("fallbacks", []):
                code = str(fallback.get("code", "unknown"))
                fallback_counts[code] += 1
                if code not in fallback_reasons:
                    fallback_reasons[code] = fallback.get("reason", "")
            if o.perturb_log_enabled:
                perturb_enabled_count += sum(
                    1 for item in out.get("perturb_logs", []) if item.get("enabled"))

        summary = {
            "epoch": epoch, "global_step": global_step,
            "batches": batch_count,
            "init_source": dict(init_sources),
            "init_status": dict(init_counts),
            "refiner_status": dict(refiner_counts),
            "imu_used": bool(imu_used_count),
            "imu_prior_active": bool(imu_prior_active_count),
            "T_final_none_rate": (t_final_none_count / batch_count) if batch_count else 0.0,
            "fallback_counts": dict(fallback_counts),
            "fallback_reasons": fallback_reasons,
            "perturb_enabled_count": perturb_enabled_count,
            "dt": time.time() - epoch_start,
        }
        for key in ("loss", "loss_calib", "loss_matching", "loss_smooth",
                    "loss_init", "loss_obs", "loss_deskew", "can_output"):
            summary[key] = epoch_loss[key] / batch_count if batch_count else 0.0
        log.info("epoch summary " + json.dumps(summary, ensure_ascii=False))
        log.metric(epoch, batches=batch_count,
                   loss=summary["loss"], loss_calib=summary["loss_calib"],
                   loss_matching=summary["loss_matching"],
                   loss_smooth=summary["loss_smooth"], loss_init=summary["loss_init"],
                   loss_obs=summary["loss_obs"], loss_deskew=summary["loss_deskew"],
                   can_output=summary["can_output"],
                   imu_used=summary["imu_used"],
                   imu_prior_active=summary["imu_prior_active"],
                   T_final_none_rate=summary["T_final_none_rate"],
                   init_status=json.dumps(summary["init_status"], ensure_ascii=False),
                   refiner_status=json.dumps(summary["refiner_status"], ensure_ascii=False),
                   fallback_counts=json.dumps(summary["fallback_counts"], ensure_ascii=False),
                   dt=summary["dt"])
        log.info(f"epoch {epoch}/{o.epochs} finished (global_step={global_step})")
        if stop:
            log.info(f"reached max_steps={max_steps}, stop training")
            break

    torch.save({"model": model.state_dict(), "cfg": cfg,
                "epochs": o.epochs, "steps": global_step}, last_path)
    log.info(f"saved trained weights: {last_path}")

    if o.visualize:
        state_init = load_state(init_path)
        model_before = build_rc_autocalib_model(cfg).to(device).eval()
        model_before.load_state_dict(state_init["model"], strict=True)
        model_after = build_rc_autocalib_model(cfg).to(device).eval()
        model_after.load_state_dict(load_state(last_path)["model"], strict=True)
        data = prepare_viz_data(
            Path(o.data_dir), cfg, disp_hw=(o.disp_h, o.disp_w),
            display_points=o.display_points, model_points=o.model_points, seed=o.seed,
            layout=o.layout, sample_name=o.viz_sample,
            pcd_dir=Path(o.pcd_dir) if o.pcd_dir else None,
        )
        metrics = run_visualization(model_before, model_after, data,
                                    run_dir / "vis", device)
        write_summary(metrics, run_dir)
        log.info(f"visualization: {run_dir / 'vis'}")
        log.info(f"rot err(before/after)={metrics['rot_before_vs_gt_deg']:.3f}/"
                 f"{metrics['rot_after_vs_gt_deg']:.3f} deg, "
                 f"trans err={metrics['trans_before_vs_gt_m']:.3f}/"
                 f"{metrics['trans_after_vs_gt_m']:.3f} m")
        log.info(f"visualization fallback: before={metrics['before_T_source']}, "
                 f"after={metrics['after_T_source']}, "
                 f"before_fallbacks={metrics['before_fallbacks']}, "
                 f"after_fallbacks={metrics['after_fallbacks']}")

    log.info("done.")
    log.close()


if __name__ == "__main__":
    main()
