# -*- coding: utf-8 -*-
"""训练前后标定结果对比：稠密可视化 + 定量指标。

与 manual_calib/lidar2camera_projection_0.png 同风格：
使用**全分辨率图像 + 全部点云 + ring 着色**，并额外输出训练前后逐点位移图，
避免抽稀后看不出差异。

用法：
  python yololite/main.py --mode smoke --steps 0 --out yololite/init.pt
  python yololite/main.py --mode smoke --steps 5 --out yololite/trained.pt
  python yololite/visualize_calib.py --init yololite/init.pt --trained yololite/trained.pt
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import read_cam_K, read_json, read_lidar_to_cam, read_pcd  # noqa: E402
from yololite.nn import build_rc_autocalib_model  # noqa: E402
from yololite.nn.modules import scale_intrinsics  # noqa: E402


# ----------------------------------------------------------------------------
# 指标与几何
# ----------------------------------------------------------------------------
def rot_err_deg(A, B):
    dR = A[:3, :3] @ B[:3, :3].T
    c = (np.trace(dR) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def trans_err(A, B):
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3]))


def to_camera(pts, T):
    xyz = np.asarray(pts)[:, :3]
    return xyz @ T[:3, :3].T + T[:3, 3]


def project(pts_cam, K, hw):
    z = pts_cam[:, 2]
    uv = pts_cam[:, :2] / np.maximum(z[:, None], 1e-6) @ K[:2, :2].T + K[:2, 2]
    ok = ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < hw[1])
          & (uv[:, 1] >= 0) & (uv[:, 1] < hw[0]))
    return uv, ok


def projection_error(pts, A, B, K, hw):
    ua, ma = project(to_camera(pts, A), K, hw)
    ub, mb = project(to_camera(pts, B), K, hw)
    ok = ma & mb
    if not ok.any():
        return float("nan")
    return float(np.linalg.norm(ua[ok] - ub[ok], axis=1).mean())


def load_state(path):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"[警告] 权重不存在，将使用随机初始化: {p}")
        return None
    return torch.load(p, map_location="cpu", weights_only=False)


# ----------------------------------------------------------------------------
# 数据准备：模型输入用小图，可视化用全分辨率 + 全部点
# ----------------------------------------------------------------------------
def prepare_data(args, cfg):
    data_dir = Path(args.data_dir)
    calib_path = data_dir / "model_calib.json"
    if calib_path.exists():
        calib = read_json(calib_path)
        src_K = np.asarray(calib["cam_K"], dtype=np.float64)
        T0 = np.asarray(calib["T_init"], dtype=np.float64)
        Tgt = np.asarray(calib["gt_T"], dtype=np.float64)
        src_h, src_w = int(calib.get("image_h", 1080)), int(calib.get("image_w", 1920))
    else:
        src_K = read_cam_K(data_dir)
        T0 = read_lidar_to_cam(data_dir)
        Tgt = T0.copy()
        src_h, src_w = 1080, 1920

    img = cv2.imread(str(data_dir / "0.png"), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {data_dir / '0.png'}")
    if img.shape[0] > src_h:
        img = img[:src_h]

    Hm, Wm = [int(v) for v in cfg["img_size"]]
    img_model = cv2.resize(img, (Wm, Hm), interpolation=cv2.INTER_AREA)
    K_model = (np.asarray(cfg["cam_K"], dtype=np.float64)
               if cfg.get("cam_K") is not None else
               scale_intrinsics(torch.from_numpy(src_K), (src_h, src_w), (Hm, Wm)).numpy())

    Hd, Wd = args.disp_h, args.disp_w
    img_disp = cv2.resize(img, (Wd, Hd), interpolation=cv2.INTER_AREA)
    K_disp = scale_intrinsics(torch.from_numpy(src_K), (src_h, src_w), (Hd, Wd)).numpy()

    radar_path = data_dir / "radar.npy"
    if radar_path.exists():
        pts_all = np.asarray(np.load(radar_path), dtype=np.float32)
    else:
        xyz, intensity = read_pcd(data_dir / "0.pcd", max_points=0)
        pts_all = xyz if intensity is None else np.concatenate([xyz, intensity[:, None]], 1)

    ring = None
    pcd_path = data_dir / "0.pcd"
    if pcd_path.exists():
        xyz_pcd, _, ring_pcd = read_pcd(pcd_path, max_points=0, with_ring=True)
        if xyz_pcd.shape[0] == pts_all.shape[0]:
            ring = ring_pcd
            print(f"[信息] 使用 PCD ring 着色（{xyz_pcd.shape[0]} 点，ring 0~{int(ring.max())}）")
    if ring is None:
        print("[警告] 无法对齐 ring 字段，退化为 intensity 着色")

    if args.display_points and pts_all.shape[0] > args.display_points:
        idx = np.random.default_rng(args.seed).choice(pts_all.shape[0], args.display_points, False)
        pts_disp = pts_all[idx]
        ring_disp = ring[idx] if ring is not None else None
    else:
        pts_disp = pts_all
        ring_disp = ring

    if args.model_points and pts_all.shape[0] > args.model_points:
        idx = np.random.default_rng(args.seed + 1).choice(pts_all.shape[0], args.model_points, False)
        pts_model = pts_all[idx]
    else:
        pts_model = pts_all

    return {
        "img_model": img_model, "K_model": K_model, "pts_model": pts_model,
        "img_disp": img_disp, "K_disp": K_disp, "pts_disp": pts_disp,
        "ring_disp": ring_disp, "hw_disp": (Hd, Wd),
        "T0": T0, "Tgt": Tgt,
    }


def predict(model, image_t, radar_t, T0_t, device):
    with torch.no_grad():
        out = model(image_t.to(device), radar_t.to(device), T0_t.to(device))
    return {"T_final": out["T_final"][0].cpu().numpy(),
            "T_steps": out["T_steps"][0].cpu().numpy()}


# ----------------------------------------------------------------------------
# 可视化
# ----------------------------------------------------------------------------
def draw_ring_projection(img_bgr, K, pts_cam, ring, hw, out_path, title):
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    uv, ok = project(pts_cam, K, hw)
    if not ok.any():
        print(f"[警告] {title} 无点投影到图像内")
    else:
        c = ring[ok] if ring is not None else np.zeros(ok.sum())
        sc = ax.scatter(uv[ok, 0], uv[ok, 1], s=4.0, c=c, cmap="hsv",
                        alpha=0.75, edgecolors="none",
                        vmin=(float(np.nanmin(c)) if ring is not None else 0),
                        vmax=(float(np.nanmax(c)) if ring is not None else 1))
        cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label("LiDAR ring" if ring is not None else "value")
    ax.set_xlim(0, hw[1]); ax.set_ylim(hw[0], 0)
    ax.set_title(title, fontsize=14)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def draw_delta_projection(img_bgr, K, pts, Tb, Ta, hw, out_path):
    """全分辨率：按训练前后逐点像素位移着色，直接看出改变量。"""
    ua, ma = project(to_camera(pts, Ta), K, hw)
    ub, mb = project(to_camera(pts, Tb), K, hw)
    ok = ma & mb
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if ok.any():
        d = np.linalg.norm(ua[ok] - ub[ok], axis=1)
        sc = ax.scatter(ua[ok, 0], ua[ok, 1], s=4.5, c=d, cmap="turbo",
                        alpha=0.85, edgecolors="none")
        cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label("pixel displacement before -> after")
        print(f"[信息] 位移统计: mean={d.mean():.2f}px, median={np.median(d):.2f}px, max={d.max():.2f}px")
    ax.set_xlim(0, hw[1]); ax.set_ylim(hw[0], 0)
    ax.set_title("Training-induced per-point projection shift", fontsize=14)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def draw_delta_arrows(img_bgr, K, pts, Tb, Ta, hw, out_path, max_arrows=1800):
    ua, ma = project(to_camera(pts, Ta), K, hw)
    ub, mb = project(to_camera(pts, Tb), K, hw)
    ok = ma & mb
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if ok.any():
        uv0, duv = ub[ok], ua[ok] - ub[ok]
        if uv0.shape[0] > max_arrows:
            idx = np.random.default_rng(0).choice(uv0.shape[0], max_arrows, False)
            uv0, duv = uv0[idx], duv[idx]
        ax.quiver(uv0[:, 0], uv0[:, 1], duv[:, 0], duv[:, 1],
                  angles="xy", scale_units="xy", scale=1, color="red",
                  width=0.0006, alpha=0.85)
    ax.set_xlim(0, hw[1]); ax.set_ylim(hw[0], 0)
    ax.set_title("Displacement arrows (before -> after, red)", fontsize=14)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def draw_side_by_side(img_bgr, K, pts, Tb, Ta, Tgt, ring, hw, metrics, out_path):
    """同一帧、同一 ring 着色的 before/after 并排大图，带误差文字标注。"""
    fig, axes = plt.subplots(1, 2, figsize=(20, 7))
    infos = (
        ("BEFORE training", Tb, "#ff4040",
         metrics["rot_before_vs_gt_deg"], metrics["trans_before_vs_gt_m"]),
        ("AFTER training", Ta, "#35dd35",
         metrics["rot_after_vs_gt_deg"], metrics["trans_after_vs_gt_m"]),
    )
    for ax, (title, T, color, rot, trans) in zip(axes, infos):
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        uv, ok = project(to_camera(pts, T), K, hw)
        if ok.any():
            c = ring[ok] if ring is not None else np.zeros(ok.sum())
            ax.scatter(uv[ok, 0], uv[ok, 1], s=4.0, c=c, cmap="hsv",
                       alpha=0.75, edgecolors="none",
                       vmin=(float(np.nanmin(c)) if ring is not None else 0),
                       vmax=(float(np.nanmax(c)) if ring is not None else 1))
        ax.text(0.02, 0.05, f"vs GT: rot {rot:.2f} deg\ntrans {trans:.3f} m",
                transform=ax.transAxes, color="white", fontsize=11,
                bbox=dict(facecolor="black", alpha=0.65, pad=6))
        ax.set_title(title, color=color, fontsize=16, fontweight="bold")
        ax.set_xlim(0, hw[1]); ax.set_ylim(hw[0], 0)
        ax.axis("off")
    fig.suptitle("Before / After point-cloud projection (ring-colored, same view)",
                 fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def draw_shift_correspondence(img_bgr, K, pts, Tb, Ta, hw, out_path, topn=400):
    """位移最大的若干点：红 x=训练前，绿点=训练后，黄箭头=移动方向。"""
    ua, ma = project(to_camera(pts, Ta), K, hw)
    ub, mb = project(to_camera(pts, Tb), K, hw)
    ok = ma & mb
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if ok.any():
        d = np.linalg.norm(ua[ok] - ub[ok], axis=1)
        idx = np.argsort(d)[-min(topn, d.size):]
        a, b = ua[ok][idx], ub[ok][idx]
        ax.scatter(b[:, 0], b[:, 1], s=22, marker="x", c="red",
                   linewidths=1.4, label="before (red x)")
        ax.scatter(a[:, 0], a[:, 1], s=16, marker="o", c="lime",
                   edgecolors="black", linewidths=0.3, label="after (green o)")
        for p0, p1 in zip(b, a):
            ax.annotate("", xy=p1, xytext=p0,
                        arrowprops=dict(arrowstyle="->", color="yellow",
                                        lw=0.8, alpha=0.85))
        ax.legend(loc="upper right", fontsize=11)
        ax.set_title(f"Top {len(idx)} shifted points: red x -> green o (yellow arrows); "
                     f"mean={d.mean():.1f}px, max={d.max():.1f}px", fontsize=14)
    ax.set_xlim(0, hw[1]); ax.set_ylim(hw[0], 0)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def draw_bev(model, image_t, radar_t, T_t, device, out_path):
    with torch.no_grad():
        views = model.data_transform(image_t.to(device), radar_t.to(device), T_t.to(device))
    r = views["IBEV_R"][0, 0].cpu().numpy()
    i = views["IBEV_I"][0, 0].cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, data, title in zip(axes, (r, i), ("IBEV_R (radar)", "IBEV_I (pseudo BEV)")):
        finite = np.isfinite(data)
        vmax = np.percentile(data[finite], 95) if finite.any() else 1.0
        ax.imshow(data, cmap="viridis", vmin=0, vmax=max(vmax, 1e-6))
        ax.set_title(title); ax.axis("off")
    fig.suptitle(out_path.stem)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def draw_iter_curve(steps_before, steps_after, Tgt, out_path):
    rb = [rot_err_deg(t, Tgt) for t in steps_before]
    ra = [rot_err_deg(t, Tgt) for t in steps_after]
    tb = [trans_err(t, Tgt) for t in steps_before]
    ta = [trans_err(t, Tgt) for t in steps_after]
    x = np.arange(1, len(rb) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, series, title, ylab in zip(
            axes, ((rb, ra), (tb, ta)),
            ("Rotation error vs iteration", "Translation error vs iteration"),
            ("degree", "meter")):
        ax.plot(x, series[0], "o-", color="red", label="before")
        ax.plot(x, series[1], "s-", color="green", label="after")
        ax.set_title(title); ax.set_ylabel(ylab); ax.set_xlabel("iteration step")
        ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def draw_delta(delta, out_path):
    M = np.abs(delta - np.eye(4))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(M, cmap="hot")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:.3g}", ha="center", va="center", color="cyan", fontsize=8)
    ax.set_title("|T_before^-1 * T_after - I|")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def draw_table(rows, out_path):
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.axis("off")
    tab = ax.table(cellText=rows, cellLoc="center", loc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1, 1.5)
    for j in range(len(rows[0])):
        tab[0, j].set_facecolor("#d9eaf7")
    ax.set_title("Calibration comparison metrics", pad=12)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="训练前后 RC-AutoCalib 标定结果稠密可视化对比")
    ap.add_argument("--data-dir", default=str(Path(__file__).parent / "manual_calib"))
    ap.add_argument("--init", default=str(Path(__file__).parent / "init.pt"))
    ap.add_argument("--trained", default=str(Path(__file__).parent / "trained.pt"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "vis_compare" / "dense"))
    ap.add_argument("--disp-h", type=int, default=1080, help="可视化图像高度（全分辨率）")
    ap.add_argument("--disp-w", type=int, default=1920, help="可视化图像宽度（全分辨率）")
    ap.add_argument("--display-points", type=int, default=0, help="可视化点数；0 表示全部")
    ap.add_argument("--model-points", type=int, default=4096, help="模型前向抽稀点数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    state_trained = load_state(args.trained)
    if state_trained is None:
        raise FileNotFoundError(f"缺少训练权重: {args.trained}")
    state_init = load_state(args.init)
    cfg = state_trained.get("cfg") or (state_init or {}).get("cfg")
    if cfg is None:
        cfg = dict(C=64, hidden=64, d_k=32, mlp_hidden=64, d_desc=32, r=4,
                   img_size=(256, 456), bev_size=(200, 200), cam_K=None,
                   bev_resolution=0.8, fv_max_tokens=512,
                   pretrained_semantic=False, use_3d_matcher=False, N=3)
    cfg = dict(cfg)
    cfg["pretrained_semantic"] = False
    cfg["use_3d_matcher"] = False

    data = prepare_data(args, cfg)
    if cfg.get("cam_K") is None:
        cfg["cam_K"] = data["K_model"].tolist()
    img_m = data["img_model"]
    image_t = torch.from_numpy(cv2.cvtColor(img_m, cv2.COLOR_BGR2RGB)
                               .astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()[None]
    radar_t = torch.from_numpy(data["pts_model"].astype(np.float32))[None]
    T0_t = torch.from_numpy(data["T0"].astype(np.float32))[None]

    model_before = build_rc_autocalib_model(cfg).to(device).eval()
    if state_init is not None:
        model_before.load_state_dict(state_init["model"], strict=True)
    else:
        print("[警告] 未加载初始权重，T_before 为随机初始化输出")
    model_after = build_rc_autocalib_model(cfg).to(device).eval()
    model_after.load_state_dict(state_trained["model"], strict=True)

    before = predict(model_before, image_t, radar_t, T0_t, device)
    after = predict(model_after, image_t, radar_t, T0_t, device)
    Tb, Ta, Tgt = before["T_final"], after["T_final"], data["Tgt"]
    delta = np.linalg.inv(Tb) @ Ta
    pts_disp, K_disp, hw = data["pts_disp"], data["K_disp"], data["hw_disp"]

    metrics = {
        "rot_before_vs_gt_deg": rot_err_deg(Tb, Tgt),
        "rot_after_vs_gt_deg": rot_err_deg(Ta, Tgt),
        "trans_before_vs_gt_m": trans_err(Tb, Tgt),
        "trans_after_vs_gt_m": trans_err(Ta, Tgt),
        "delta_rot_deg": rot_err_deg(delta, np.eye(4)),
        "delta_trans_m": trans_err(delta, np.eye(4)),
        "proj_before_vs_gt_px": projection_error(pts_disp, Tb, Tgt, K_disp, hw),
        "proj_after_vs_gt_px": projection_error(pts_disp, Ta, Tgt, K_disp, hw),
        "proj_before_vs_after_px": projection_error(pts_disp, Tb, Ta, K_disp, hw),
        "display_points": int(pts_disp.shape[0]),
        "model_points": int(data["pts_model"].shape[0]),
        "img_hw": list(hw),
    }
    pairs = [("rot", "rot_before_vs_gt_deg", "rot_after_vs_gt_deg"),
             ("trans", "trans_before_vs_gt_m", "trans_after_vs_gt_m"),
             ("proj", "proj_before_vs_gt_px", "proj_after_vs_gt_px")]
    for key, kb, ka in pairs:
        b, a = metrics[kb], metrics[ka]
        if np.isfinite(b) and b > 1e-9:
            metrics[f"{key}_improvement_pct"] = float((b - a) / b * 100.0)

    for name, mat in [("T_before", Tb), ("T_after", Ta), ("T_gt", Tgt),
                      ("T_init", data["T0"]), ("delta_T", delta)]:
        np.save(out_dir / f"{name}.npy", mat)
    np.save(out_dir / "T_steps_before.npy", before["T_steps"])
    np.save(out_dir / "T_steps_after.npy", after["T_steps"])
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    img_disp = data["img_disp"]
    ring = data["ring_disp"]
    for name, T in [("before", Tb), ("after", Ta), ("gt", Tgt)]:
        draw_ring_projection(img_disp, K_disp, to_camera(pts_disp, T), ring, hw,
                             out_dir / f"01_projection_{name}_dense.png",
                             f"{name} (ring-colored, {pts_disp.shape[0]} points)")
    draw_delta_projection(img_disp, K_disp, pts_disp, Tb, Ta, hw,
                          out_dir / "04_projection_delta_dense.png")
    draw_delta_arrows(img_disp, K_disp, pts_disp, Tb, Ta, hw,
                      out_dir / "04b_projection_delta_arrows.png")
    draw_side_by_side(img_disp, K_disp, pts_disp, Tb, Ta, Tgt, ring, hw, metrics,
                      out_dir / "04c_before_after_side_by_side.png")
    draw_shift_correspondence(img_disp, K_disp, pts_disp, Tb, Ta, hw,
                              out_dir / "04d_shift_correspondence.png")
    for name, T in [("before", Tb), ("after", Ta), ("gt", Tgt)]:
        draw_bev(model_after, image_t, radar_t,
                 torch.from_numpy(T.astype(np.float32))[None], device,
                 out_dir / f"05_bev_{name}.png")
    draw_iter_curve(before["T_steps"], after["T_steps"], Tgt,
                    out_dir / "08_iteration_error.png")
    draw_delta(delta, out_dir / "09_delta_matrix.png")
    rows = [
        ["metric", "before", "after", "improvement"],
        ["rotation err (deg)", f"{metrics['rot_before_vs_gt_deg']:.3f}",
         f"{metrics['rot_after_vs_gt_deg']:.3f}",
         f"{metrics.get('rot_improvement_pct', float('nan')):.1f}%"],
        ["translation err (m)", f"{metrics['trans_before_vs_gt_m']:.3f}",
         f"{metrics['trans_after_vs_gt_m']:.3f}",
         f"{metrics.get('trans_improvement_pct', float('nan')):.1f}%"],
        ["projection err (px)", f"{metrics['proj_before_vs_gt_px']:.2f}",
         f"{metrics['proj_after_vs_gt_px']:.2f}",
         f"{metrics.get('proj_improvement_pct', float('nan')):.1f}%"],
    ]
    draw_table(rows, out_dir / "10_metric_table.png")

    print(f"display points={pts_disp.shape[0]}, image={hw[1]}x{hw[0]}")
    print(f"T_before vs gt: rot={metrics['rot_before_vs_gt_deg']:.3f} deg, "
          f"trans={metrics['trans_before_vs_gt_m']:.3f} m")
    print(f"T_after  vs gt: rot={metrics['rot_after_vs_gt_deg']:.3f} deg, "
          f"trans={metrics['trans_after_vs_gt_m']:.3f} m")
    print(f"delta (before -> after): rot={metrics['delta_rot_deg']:.3f} deg, "
          f"trans={metrics['delta_trans_m']:.3f} m")
    print(f"输出目录: {out_dir}")


if __name__ == "__main__":
    main()
