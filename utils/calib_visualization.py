# -*- coding: utf-8 -*-
"""标定结果可视化（utils 层，输出侧）。

只接收「模型 + 已准备好的数据字典」，不负责读文件/解析标定，输入侧见 data/。
"""

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .calib_metrics import compute_calib_metrics, project, to_camera, trans_err, rot_err_deg


def predict_calib(model, image_t, radar_t, T0_t, device, imu: dict = None):
    kwargs = {}
    if imu:
        seq = imu.get("imu_seq")
        stamps = imu.get("imu_ts")
        cam = imu.get("cam_ts")
        if isinstance(seq, torch.Tensor):
            kwargs["imu_seq"] = (seq.unsqueeze(0) if seq.ndim == 2 else seq).to(device)
        if isinstance(stamps, torch.Tensor):
            kwargs["imu_ts"] = (stamps.unsqueeze(0) if stamps.ndim == 1 else stamps).to(device)
        if isinstance(cam, torch.Tensor):
            kwargs["cam_ts"] = (cam.unsqueeze(0) if cam.ndim == 1 else cam).to(device)
    with torch.no_grad():
        out = model(image_t.to(device), radar_t.to(device), T0_t.to(device), **kwargs)
    gate_ok = out.get("T_final") is not None
    T_used = out["T_final"] if gate_ok else out["T_pred"]
    init_out = out.get("init_out") or {}
    refiner_out = out.get("refiner_out") or {}
    return {
        "T_final": T_used[0].cpu().numpy(),
        "T_steps": out["T_steps"][0].cpu().numpy(),
        "output_gate_ok": bool(gate_ok),
        "T_source": "T_final" if gate_ok else "T_pred_fallback",
        "can_output": out["can_output"][0].cpu().item(),
        "init_status": init_out.get("init_status", "none"),
        "refiner_status": refiner_out.get("refiner_status", "none"),
        "init_source": out.get("init_source", "unknown"),
        "imu_used": bool(out.get("imu_used", False)),
        "imu_prior_active": bool(out.get("imu_prior_active", False)),
        "fallbacks": out.get("fallbacks", []),
    }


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
        fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01).set_label(
            "LiDAR ring" if ring is not None else "value")
    ax.set_xlim(0, hw[1]); ax.set_ylim(hw[0], 0)
    ax.set_title(title, fontsize=14); ax.axis("off")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def draw_delta_projection(img_bgr, K, pts, Tb, Ta, hw, out_path):
    ua, ma = project(to_camera(pts, Ta), K, hw)
    ub, mb = project(to_camera(pts, Tb), K, hw)
    ok = ma & mb
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if ok.any():
        d = np.linalg.norm(ua[ok] - ub[ok], axis=1)
        sc = ax.scatter(ua[ok, 0], ua[ok, 1], s=4.5, c=d, cmap="turbo",
                        alpha=0.85, edgecolors="none")
        fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01).set_label(
            "pixel displacement before -> after")
        print(f"[信息] 位移统计: mean={d.mean():.2f}px, median={np.median(d):.2f}px, max={d.max():.2f}px")
    ax.set_xlim(0, hw[1]); ax.set_ylim(hw[0], 0)
    ax.set_title("Training-induced per-point projection shift", fontsize=14)
    ax.axis("off")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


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
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def draw_side_by_side(img_bgr, K, pts, Tb, Ta, Tgt, ring, hw, metrics, out_path):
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
        ax.set_xlim(0, hw[1]); ax.set_ylim(hw[0], 0); ax.axis("off")
    fig.suptitle("Before / After point-cloud projection (ring-colored, same view)", fontsize=15)
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)


def draw_shift_correspondence(img_bgr, K, pts, Tb, Ta, hw, out_path, topn=400):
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
                        arrowprops=dict(arrowstyle="->", color="yellow", lw=0.8, alpha=0.85))
        ax.legend(loc="upper right", fontsize=11)
        ax.set_title(f"Top {len(idx)} shifted points: red x -> green o; "
                     f"mean={d.mean():.1f}px, max={d.max():.1f}px", fontsize=14)
    ax.set_xlim(0, hw[1]); ax.set_ylim(hw[0], 0); ax.axis("off")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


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


def draw_runtime_panel(before: dict, after: dict, data: dict, out_path: Path) -> None:
    lines = [
        f"sample: {data.get('sample_dir', 'flat')}",
        f"T_init in data: {data.get('T0_available', True)}",
        f"IMU loaded: {bool(data.get('imu'))}",
        "",
        f"before: gate={before['output_gate_ok']}, source={before['T_source']}, "
        f"can_output={before['can_output']}",
        f"before: init={before['init_status']}, init_source={before['init_source']}, "
        f"refiner={before['refiner_status']}, imu_used={before['imu_used']}, "
        f"imu_prior={before['imu_prior_active']}",
        f"after:  gate={after['output_gate_ok']}, source={after['T_source']}, "
        f"can_output={after['can_output']}",
        f"after:  init={after['init_status']}, init_source={after['init_source']}, "
        f"refiner={after['refiner_status']}, imu_used={after['imu_used']}, "
        f"imu_prior={after['imu_prior_active']}",
        "",
        "fallbacks (before):",
    ]
    fb_before = [f"  - {f.get('code')}: {f.get('status', f.get('reason', ''))}"
                 for f in before.get("fallbacks", [])]
    lines.extend(fb_before if fb_before else ["  - none"])
    lines.append("fallbacks (after):")
    fb_after = [f"  - {f.get('code')}: {f.get('status', f.get('reason', ''))}"
                for f in after.get("fallbacks", [])]
    lines.extend(fb_after if fb_after else ["  - none"])
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.axis("off")
    ax.text(0.01, 0.98, "\n".join(lines), va="top", ha="left", fontsize=10,
            family="monospace")
    ax.set_title("Runtime gate / fallback diagnostics", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_visualization(model_before, model_after, data: dict, out_dir: Path,
                      device: str = "cpu") -> dict:
    """统一串联入口：推理 → 指标 → 图像 → metrics.json。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_t = torch.from_numpy(cv2.cvtColor(data["img_model"], cv2.COLOR_BGR2RGB)
                               .astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()[None]
    radar_t = torch.from_numpy(data["pts_model"].astype(np.float32))[None]
    T0_t = torch.from_numpy(data["T0"].astype(np.float32))[None]

    imu = data.get("imu") or {}
    before = predict_calib(model_before, image_t, radar_t, T0_t, device, imu)
    after = predict_calib(model_after, image_t, radar_t, T0_t, device, imu)
    Tb, Ta, Tgt = before["T_final"], after["T_final"], data["Tgt"]
    pts, K, hw = data["pts_disp"], data["K_disp"], data["hw_disp"]
    metrics = compute_calib_metrics(Tb, Ta, Tgt, pts, K, hw)
    metrics["display_points"] = int(pts.shape[0])
    metrics["model_points"] = int(data["pts_model"].shape[0])
    metrics["sample_dir"] = data.get("sample_dir", "flat")
    metrics["T_init_in_data"] = bool(data.get("T0_available", True))
    metrics["imu_loaded"] = bool(imu)
    for tag, pred in (("before", before), ("after", after)):
        metrics[f"{tag}_output_gate_ok"] = pred["output_gate_ok"]
        metrics[f"{tag}_T_source"] = pred["T_source"]
        metrics[f"{tag}_can_output"] = pred["can_output"]
        metrics[f"{tag}_init_status"] = pred["init_status"]
        metrics[f"{tag}_refiner_status"] = pred["refiner_status"]
        metrics[f"{tag}_init_source"] = pred["init_source"]
        metrics[f"{tag}_imu_used"] = pred["imu_used"]
        metrics[f"{tag}_imu_prior_active"] = pred["imu_prior_active"]
        metrics[f"{tag}_fallbacks"] = pred["fallbacks"]

    for name, mat in [("T_before", Tb), ("T_after", Ta), ("T_gt", Tgt),
                      ("T_init", data["T0"]), ("delta_T", np.linalg.inv(Tb) @ Ta)]:
        np.save(out_dir / f"{name}.npy", mat)
    np.save(out_dir / "T_steps_before.npy", before["T_steps"])
    np.save(out_dir / "T_steps_after.npy", after["T_steps"])
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    img, ring = data["img_disp"], data["ring_disp"]
    for name, T in [("before", Tb), ("after", Ta), ("gt", Tgt)]:
        draw_ring_projection(img, K, to_camera(pts, T), ring, hw,
                             out_dir / f"01_projection_{name}_dense.png",
                             f"{name} (ring-colored, {pts.shape[0]} points)")
    draw_delta_projection(img, K, pts, Tb, Ta, hw, out_dir / "04_projection_delta_dense.png")
    draw_delta_arrows(img, K, pts, Tb, Ta, hw, out_dir / "04b_projection_delta_arrows.png")
    draw_side_by_side(img, K, pts, Tb, Ta, Tgt, ring, hw, metrics,
                      out_dir / "04c_before_after_side_by_side.png")
    draw_shift_correspondence(img, K, pts, Tb, Ta, hw,
                              out_dir / "04d_shift_correspondence.png")
    for name, T in [("before", Tb), ("after", Ta), ("gt", Tgt)]:
        draw_bev(model_after, image_t, radar_t,
                 torch.from_numpy(T.astype(np.float32))[None], device,
                 out_dir / f"05_bev_{name}.png")
    draw_iter_curve(before["T_steps"], after["T_steps"], Tgt,
                    out_dir / "08_iteration_error.png")
    draw_delta(np.linalg.inv(Tb) @ Ta, out_dir / "09_delta_matrix.png")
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
    draw_runtime_panel(before, after, data, out_dir / "11_runtime_diagnostics.png")
    return metrics
