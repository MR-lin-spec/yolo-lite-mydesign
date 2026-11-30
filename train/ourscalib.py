#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内参格式转换：用户 intrinsics.json -> OpenCalib 格式
每个相机生成一个独立文件：<sensor_name>-intrinsic.json

支持：
- 8 参数 rational 模型：[k1, k2, p1, p2, k3, k4, k5, k6]
- 4 参数模型：[k1, k2, k3, k4]（请自行确认是标准模型还是鱼眼模型）

用法：
  python ours2calib.py intrinsics.json output_dir
"""

import json
import os
import sys


def build_cam_K(fx, fy, cx, cy):
    return {
        "rows": 3,
        "cols": 3,
        "type": 6,
        "continuous": True,
        "data": [
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ],
    }


def build_cam_dist(params, sensor_name):
    """
    根据字段判断畸变模型：
    - 存在 p1/p2/k5/k6 时，输出 8 参数 rational 顺序：
      [k1, k2, p1, p2, k3, k4, k5, k6]
    - 否则输出 4 参数：
      [k1, k2, k3, k4]
    """
    has_tangential = any(k in params for k in ("p1", "p2"))
    has_high_radial = any(k in params for k in ("k5", "k6"))

    if has_tangential or has_high_radial:
        dist_coeffs = [
            params.get("k1", 0.0),
            params.get("k2", 0.0),
            params.get("p1", 0.0),
            params.get("p2", 0.0),
            params.get("k3", 0.0),
            params.get("k4", 0.0),
            params.get("k5", 0.0),
            params.get("k6", 0.0),
        ]
        cols = 8
    else:
        dist_coeffs = [
            params.get("k1", 0.0),
            params.get("k2", 0.0),
            params.get("k3", 0.0),
            params.get("k4", 0.0),
        ]
        cols = 4
        print(
            f"警告: {sensor_name} 使用 4 参数畸变 [k1,k2,k3,k4]，"
            f"请确认是标准模型还是鱼眼模型！"
        )

    return {
        "rows": 1,
        "cols": cols,
        "type": 6,
        "continuous": True,
        "data": [dist_coeffs],
    }


def convert_one(sensor_name, params, output_dir):
    if "fx" not in params or "fy" not in params:
        print(f"警告: {sensor_name} 缺少 fx/fy，已跳过")
        return None

    cam_K = build_cam_K(
        params["fx"], params["fy"], params["cx"], params["cy"]
    )
    cam_dist = build_cam_dist(params, sensor_name)

    json_key = f"{sensor_name}-intrinsic"
    output = {
        json_key: {
            "sensor_name": sensor_name,
            "target_sensor_name": sensor_name,
            "device_type": "camera",
            "param_type": "intrinsic",
            "param": {
                "img_dist_w": 1920,
                "img_dist_h": 1080,
                "cam_K": cam_K,
                "cam_dist": cam_dist,
            },
        }
    }

    filepath = os.path.join(output_dir, f"{sensor_name}-intrinsic.json")
    with open(filepath, "w") as f:
        json.dump(output, f, indent=4)

    print(f"已生成: {filepath}")
    return filepath


def main():
    if len(sys.argv) < 3:
        print("用法: python ours2calib.py <intrinsics.json> <输出目录>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_dir = sys.argv[2]

    with open(input_file, "r") as f:
        raw_data = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
#标定工具使用1
    count = 0
    for sensor_name, params in raw_data.items():
        if convert_one(sensor_name, params, output_dir) is not None:
            count += 1

    print(f"\n共生成 {count} 个内参文件")


if __name__ == "__main__":
    main()
