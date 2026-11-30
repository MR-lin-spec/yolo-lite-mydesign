#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
外参格式转换：用户绝对位姿 -> OpenCalib 相对外参

用户输入 extrinsics.json：
  {
    "sensor_name": [tx, ty, tz, qw, qx, qy, qz],
    ...
  }
注意：四元数顺序是 w 在前！

每个传感器给的是相对参考系的绝对位姿：
  T_ref_sensor = [R(q) | t]

本脚本计算：
  T_target_sensor = inv(T_ref_target) @ T_ref_sensor
并输出：
  <sensor>-to-<target>-extrinsic.json

用法：
  python ours2calib_extri.py extrinsics.json output_dir target_sensor_name

示例：
  python ours2calib_extri.py extrinsics.json ./extrinsics_out camera_h120ua_front
"""

import json
import math
import os
import sys


def quaternion_to_rotation_matrix(qw, qx, qy, qz):
    """四元数 [qw, qx, qy, qz] -> 3x3 旋转矩阵"""
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm == 0:
        raise ValueError("Quaternion norm is zero")

    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm

    R = [
        [
            1 - 2 * (qy * qy + qz * qz),
            2 * (qx * qy - qw * qz),
            2 * (qx * qz + qw * qy),
        ],
        [
            2 * (qx * qy + qw * qz),
            1 - 2 * (qx * qx + qz * qz),
            2 * (qy * qz - qw * qx),
        ],
        [
            2 * (qx * qz - qw * qy),
            2 * (qy * qz + qw * qx),
            1 - 2 * (qx * qx + qy * qy),
        ],
    ]
    return R


def parse_pose(params):
    """
    params: [tx, ty, tz, qw, qx, qy, qz]
    返回 R (3x3), t (3)
    """
    if len(params) != 7:
        raise ValueError("位姿参数必须是 7 个值: [tx,ty,tz,qw,qx,qy,qz]")

    tx, ty, tz = params[0], params[1], params[2]
    qw, qx, qy, qz = params[3], params[4], params[5], params[6]

    R = quaternion_to_rotation_matrix(qw, qx, qy, qz)
    t = [tx, ty, tz]
    return R, t


def mat3_transpose(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def mat3_mul(A, B):
    return [
        [sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def mat3_vec_mul(A, v):
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def compute_relative_pose(target_params, sensor_params):
    """
    T_target_sensor = inv(T_ref_target) @ T_ref_sensor

    其中 inv([R|t]) = [R^T | -R^T t]
    所以：
      R_rel = R_target^T @ R_sensor
      t_rel = R_target^T @ (t_sensor - t_target)
    """
    R_target, t_target = parse_pose(target_params)
    R_sensor, t_sensor = parse_pose(sensor_params)

    R_target_T = mat3_transpose(R_target)

    R_rel = mat3_mul(R_target_T, R_sensor)

    t_diff = [
        t_sensor[i] - t_target[i]
        for i in range(3)
    ]
    t_rel = mat3_vec_mul(R_target_T, t_diff)

    return R_rel, t_rel


def build_extrinsic_json(sensor_name, target_sensor_name, R, t):
    transform_data = [
        [round(R[0][0], 10), round(R[0][1], 10), round(R[0][2], 10), round(t[0], 10)],
        [round(R[1][0], 10), round(R[1][1], 10), round(R[1][2], 10), round(t[1], 10)],
        [round(R[2][0], 10), round(R[2][1], 10), round(R[2][2], 10), round(t[2], 10)],
        [0, 0, 0, 1],
    ]

    json_key = f"{sensor_name}-to-{target_sensor_name}-extrinsic"
    return {
        json_key: {
            "sensor_name": sensor_name,
            "target_sensor_name": target_sensor_name,
            "device_type": "relational",
            "param_type": "extrinsic",
            "param": {
                "time_lag": 0,
                "sensor_calib": {
                    "rows": 4,
                    "cols": 4,
                    "type": 6,
                    "continuous": True,
                    "data": transform_data,
                },
            },
        }
    }


def main():
    if len(sys.argv) < 4:
        print(
            "用法: python ours2calib_extri.py "
            "<extrinsics.json> <输出目录> <target_sensor_name>"
        )
        print(
            "示例: python ours2calib_extri.py extrinsics.json ./out "
            "camera_h120ua_front"
        )
        sys.exit(1)

    input_file = sys.argv[1]
    output_dir = sys.argv[2]
    target_sensor_name = sys.argv[3]

    with open(input_file, "r") as f:
        raw_data = json.load(f)

    if target_sensor_name not in raw_data:
        print(f"错误: 输入文件中找不到 target_sensor_name={target_sensor_name}")
        print(f"可用传感器: {list(raw_data.keys())}")
        sys.exit(1)

    target_params = raw_data[target_sensor_name]
    os.makedirs(output_dir, exist_ok=True)

    count = 0
    for sensor_name, sensor_params in raw_data.items():
        try:
            R_rel, t_rel = compute_relative_pose(target_params, sensor_params)
        except Exception as e:
            print(f"警告: 计算 {sensor_name} -> {target_sensor_name} 失败: {e}")
            continue

        output = build_extrinsic_json(
            sensor_name, target_sensor_name, R_rel, t_rel
        )

        filename = f"{sensor_name}-to-{target_sensor_name}-extrinsic.json"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "w") as f:
            json.dump(output, f, indent=4)

        print(f"已生成: {filepath}")
        count += 1

    print(f"\n共生成 {count} 个外参文件")


if __name__ == "__main__":
    main()
