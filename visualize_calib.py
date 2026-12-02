# -*- coding: utf-8 -*-
"""兼容入口：可视化逻辑已迁移到 utils/calib_visualization.py，输入读取迁移到 data/。

  python yololite/visualize_calib.py --init yololite/init.pt --trained yololite/trained.pt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from yololite.data import prepare_viz_data
from yololite.nn import build_rc_autocalib_model
from yololite.utils.calib_visualization import run_visualization
from yololite.utils.calib_logger import write_summary


def load_state(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"权重不存在: {p}")
    return torch.load(p, map_location="cpu", weights_only=False)


def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="训练前后标定结果可视化对比")
    ap.add_argument("--data-dir", default=str(root / "manual_calib"))
    ap.add_argument("--init", default=str(root / "init.pt"))
    ap.add_argument("--trained", default=str(root / "trained.pt"))
    ap.add_argument("--out", default=str(root / "vis_compare" / "dense"))
    ap.add_argument("--disp-h", type=int, default=1080)
    ap.add_argument("--disp-w", type=int, default=1920)
    ap.add_argument("--display-points", type=int, default=0)
    ap.add_argument("--model-points", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--layout", default="auto", choices=("auto", "flat", "sample_dirs"))
    ap.add_argument("--sample", default=None,
                    help="sample_dirs 中选择具体样本目录名；默认取第一个")
    ap.add_argument("--pcd-dir", default=None,
                    help="原始 PCD 目录；默认从采集序列目录自动查找")
    ap.add_argument("--model-config", default=None,
                    help="可选：用指定 profile YAML 覆盖权重中的模型配置")
    a = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    st_trained = load_state(a.trained)
    st_init = load_state(a.init)
    cfg = dict(st_trained.get("cfg") or st_init.get("cfg") or {})
    if a.model_config:
        from yololite.utils.calib_config import load_yaml, resolve_path
        file_cfg = load_yaml(resolve_path(a.model_config, root))
        for key, value in file_cfg.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key] = {**cfg[key], **value}
            else:
                cfg[key] = value
    if not cfg:
        cfg = dict(C=64, hidden=64, d_k=32, mlp_hidden=64, d_desc=32, r=4,
                   img_size=(256, 456), bev_size=(200, 200), cam_K=None,
                   bev_resolution=0.8, fv_max_tokens=512,
                   pretrained_semantic=False, use_3d_matcher=False, N=3)
    if cfg.get("parameters"):
        cfg["parameters"]["pretrained_semantic"] = False
        cfg["parameters"]["use_3d_matcher"] = False
    else:
        cfg["pretrained_semantic"] = False
        cfg["use_3d_matcher"] = False

    data = prepare_viz_data(Path(a.data_dir), cfg, (a.disp_h, a.disp_w),
                            a.display_points, a.model_points, a.seed,
                            layout=a.layout, sample_name=a.sample,
                            pcd_dir=Path(a.pcd_dir) if a.pcd_dir else None)
    if cfg.get("cam_K") is None:
        cfg["cam_K"] = data["K_model"].tolist()

    m_before = build_rc_autocalib_model(cfg).to(device).eval()
    m_before.load_state_dict(st_init["model"], strict=True)
    m_after = build_rc_autocalib_model(cfg).to(device).eval()
    m_after.load_state_dict(st_trained["model"], strict=True)

    metrics = run_visualization(m_before, m_after, data, Path(a.out), device)
    write_summary(metrics, Path(a.out))
    print(f"rot err(before/after)={metrics['rot_before_vs_gt_deg']:.3f}/"
          f"{metrics['rot_after_vs_gt_deg']:.3f} deg")
    print(f"trans err(before/after)={metrics['trans_before_vs_gt_m']:.3f}/"
          f"{metrics['trans_after_vs_gt_m']:.3f} m")
    print(f"输出目录: {a.out}")


if __name__ == "__main__":
    main()
