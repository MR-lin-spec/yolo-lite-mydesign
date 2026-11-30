# -*- coding: utf-8 -*-
"""兼容入口：YAML 驱动的内外参/点云转换，实现位于 data/rc_autocalib_io.py。

  python yololite/convert_manual_calib.py -c yololite/cfg/rc_autocalib_experiment.yaml
  python yololite/convert_manual_calib.py --data-dir yololite/train
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.rc_autocalib_io import (  # noqa: E402
    EXTRINSIC_FILE, INTRINSIC_FILE, convert_manual_calib,
)
from yololite.utils.calib_config import load_yaml, resolve_path  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_CFG = ROOT / "cfg" / "rc_autocalib_experiment.yaml"


def load_options(argv=None):
    ap = argparse.ArgumentParser(description="manual_calib 输入格式转换（YAML 驱动）")
    ap.add_argument("--config", "-c", default=str(DEFAULT_CFG))

    def add(*a, **kw):
        kw.setdefault("default", argparse.SUPPRESS)
        ap.add_argument(*a, **kw)

    add("--data-dir")
    add("--out")
    add("--radar-out")
    add("--camera-out")
    add("--to-png", action="store_true")
    add("--max-points", type=int)
    add("--no-pcd", action="store_true")
    add("--no-perturb", dest="perturb_enabled", action="store_false",
        help="关闭训练前扰动，T_init=gt_T")
    add("--seed", type=int)
    add("--rot-range", type=float)
    add("--trans-range", type=float)
    a = ap.parse_args(argv)

    cfg = load_yaml(a.config)
    data_sec = cfg.get("data", {}) or {}
    conv_sec = cfg.get("convert", {}) or {}
    p_sec = cfg.get("perturb", {}) or {}
    # 关键：data.max_points（训练抽稀）与 convert.max_points（转换抽稀）同名，
    # 不能盲目合并 section，否则训练用的 4096 会覆盖转换用的 0，把 npy 写小。
    opts = {
        "data_dir": data_sec.get("data_dir", ROOT / "manual_calib"),
        "intrinsic_json": data_sec.get("intrinsic_json", INTRINSIC_FILE),
        "extrinsic_json": data_sec.get("extrinsic_json", EXTRINSIC_FILE),
        "out_json": conv_sec.get("out_json", "model_calib.json"),
        "radar_out": conv_sec.get("radar_out", "radar.npy"),
        "camera_out": conv_sec.get("camera_out", "radar_camera.npy"),
        "to_png": conv_sec.get("to_png", False),
        "max_points": conv_sec.get("max_points", 0),
        "no_pcd": conv_sec.get("no_pcd", False),
        # 与训练期 DataTransform 共用 YAML 的 perturb 段（兼容旧 convert 段）
        "perturb_enabled": bool(p_sec.get("convert_enabled",
                                          p_sec.get("enabled", True))),
        "seed": p_sec.get("seed", conv_sec.get("seed", 0)),
        "rot_range": p_sec.get("rot_range", conv_sec.get("rot_range", 0.2)),
        "trans_range": p_sec.get("trans_range", conv_sec.get("trans_range", 0.5)),
    }
    aliases = {"out": "out_json"}
    cli_keys = set()
    for key in ("data_dir", "out", "radar_out", "camera_out",
                "to_png", "max_points", "no_pcd", "perturb_enabled",
                "seed", "rot_range", "trans_range"):
        v = getattr(a, key, argparse.SUPPRESS)
        if v is not argparse.SUPPRESS:
            opts[aliases.get(key, key)] = v
            cli_keys.add(aliases.get(key, key))
    base = ROOT.parent
    # YAML 相对路径相对项目根目录；CLI 相对路径相对当前工作目录
    raw_data_dir = opts.get("data_dir", ROOT / "manual_calib")
    data_dir = (Path(raw_data_dir) if "data_dir" in cli_keys
                else Path(resolve_path(raw_data_dir, base)))
    for key in ("out_json", "radar_out", "camera_out"):
        v = opts.get(key)
        if not v:
            opts[key] = None
            continue
        p = Path(v)
        opts[key] = (p if p.is_absolute() or key in cli_keys
                     else data_dir / p)
    opts["data_dir"] = data_dir
    return SimpleNamespace(**opts)


def main(argv=None):
    o = load_options(argv)
    data_dir = Path(o.data_dir)
    convert_manual_calib(
        data_dir=data_dir,
        out_json=Path(o.out_json) if o.out_json else None,
        radar_out=Path(o.radar_out) if o.radar_out else None,
        camera_out=Path(o.camera_out) if o.camera_out else None,
        to_png=bool(o.to_png),
        max_points=int(o.max_points or 0),
        no_pcd=bool(o.no_pcd),
        intrinsic_name=o.intrinsic_json,
        extrinsic_name=o.extrinsic_json,
        seed=int(o.seed), rot_range=float(o.rot_range),
        trans_range=float(o.trans_range),
        perturb_enabled=bool(o.perturb_enabled),
    )
    print(f"转换抽稀上限 max_points={o.max_points}（0=全部点）")


if __name__ == "__main__":
    main()
