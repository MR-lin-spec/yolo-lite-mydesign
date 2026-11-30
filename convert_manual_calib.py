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

from data.rc_autocalib_io import convert_manual_calib  # noqa: E402
from yololite.utils.calib_config import load_yaml, merge_sections, resolve_path  # noqa: E402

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
    a = ap.parse_args(argv)

    cfg = load_yaml(a.config)
    merged = merge_sections(cfg, "convert", "data")
    opts = dict(merged)
    for key in ("data_dir", "out", "radar_out", "camera_out",
                "to_png", "max_points", "no_pcd"):
        v = getattr(a, key, argparse.SUPPRESS)
        if v is not argparse.SUPPRESS:
            opts[key] = v
    # CLI 的 --out/--radar-out/--camera-out 对应转换函数名
    opts["out_json"] = opts.pop("out", opts.get("out_json"))
    base = ROOT.parent
    data_dir = Path(resolve_path(opts.get("data_dir", ROOT / "manual_calib"), base))
    for key in ("out_json", "radar_out", "camera_out"):
        v = opts.get(key)
        if not v:
            opts[key] = None
            continue
        p = Path(v)
        opts[key] = p if p.is_absolute() else data_dir / p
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
    )


if __name__ == "__main__":
    main()
