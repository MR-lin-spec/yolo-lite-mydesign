# 自标定算法网络结构 YAML 驱动说明

## 目标与改造范围

RC-AutoCalib 现在通过 `cfg/rc_autocalib.yaml` 的 `layers` 声明顶层网络图，使用方式接近 `cfg/yolo26.yaml`：每层写明输入来源、重复数、模块名和参数，而不再由 Python 工厂固定写死模块拓扑。

RC-AutoCalib 与 YOLO 检测主干仍有一个重要区别：它有图像、雷达、外参、可选 LiDAR 等多输入，并且每次迭代需要把新外参反馈到下一轮。因此它使用自己的 YAML 图解析/执行器和 `RCAutoCalib` 容器，不经过 YOLO 单输入的 `parse_model()`，也不强行装进 `nn.Sequential`。

## YAML 结构

配置分为三部分：

```yaml
model:
  iterations: 3
  beta: 0.1
  lam: 0.75

parameters:
  C: 256
  img_size: [900, 1600]
  bev_size: [200, 200]
  # 相机内参、BEV 投影、token 上限、预训练选项等构建参数

layers:
  - [[image, radar_pc, state.T, lidar_pc], 1, DataTransform, {}]
  - [-1, 1, FeatureExtractor, {}]
  - [[1.FV_R, 1.FV_I, 0.gt_match_mask_FV], 1, FeatureMatching, {branch: fv}]
  - [[1.BEV_R, 1.BEV_I, 0.gt_match_mask_BEV], 1, FeatureMatching, {branch: bev}]
  - [[3.F_match, 2.F_match], 1, SelectiveFusion, {}]
  - [-1, 1, RegressionHead, {}]
```

可选的 IMU 运行时模块放在层图之外，由容器单独装配，不改变上述五类跟踪层的拓扑：

```yaml
parameters:
  use_imu_prior: false

preprocess:
  time_sync_aligner:
    enabled: false
    args: {max_offset: 0.1, clock_offset_init: 0.0}
  imu_preintegrator:
    enabled: false
    args: {gravity: 9.81, gravity_axis: 1, max_preint_sec: 0.5}

perception:
  sliding_window_buffer:
    enabled: false
    args: {max_frames: 20}
  observability_assessor:
    enabled: false
    args: {min_rot_excitation: 0.2, min_trans_excitation: 0.5}
```

这些开关在默认配置中关闭，以兼容当前不含 IMU 与时间戳的训练数据。启用预积分后，调用需使用关键字参数提供 `imu_seq(B,T,6)`、`imu_ts(B,T)`、`cam_ts(B,T_cam)`；缺少时间戳会立即报错。容器返回 `imu_out` 与 `sync_out` 诊断，不会将它们伪装成在线初始化或可信度保证。`use_imu_prior: true` 时，回归头接收短时角增量和预积分位移作为门控先验。

当前可观测性评估器已接入状态机：`can_output=False` 时 `strict_output=true` 会使 `T_final=None`。滑窗提供窗口读取、IMU 窗口、累计里程和停车检测；初始化器与周期校正器已具备轻量 LIO、手眼和 BA 实现，但完整未知外参在线初始化和周期全局校正仍需真实跨帧关联、厂外 IMU 外参以及可用的 LIO/BA 后端，不能仅通过 YAML 开关保证精度。

每个 layer 使用与 YOLO 相似的四元组：

```yaml
[from, repeats, module, args]
```

`module` 是已注册的顶层 RC 类名：`DataTransform`、`FeatureExtractor`、`FeatureMatching`、`SelectiveFusion` 或 `RegressionHead`。`args` 是映射形式的构造覆盖项。默认 YAML 中的空 `{}` 表示该层采用 `parameters` 的默认参数。

## 输入引用

| 引用 | 含义 |
|---|---|
| `image` | 输入 RGB 张量 |
| `radar_pc` | 源坐标系点云 |
| `lidar_pc` | 可选 LiDAR 点云，仅训练期匹配真值使用 |
| `state.T` | 当前迭代的外参矩阵 |
| `-1` | 前一层完整输出 |
| `N.key` | 第 N 层字典输出中的 `key` |

层编号从 0 开始。例：`1.FV_R` 表示第 1 层输出字典中的 FV 雷达特征。将两个匹配分支的特征接到融合层时，顺序是 `[BEV, FV]`，以对应 `SelectiveFusion(F_BEV, F_FV)` 接口。

`FeatureMatching` 必须设置 `branch: fv` 或 `branch: bev`。这用于区分两份同类型模块：FV 分支可以复用 DataTransform 构建的抗噪匹配器，BEV 分支不启用该匹配器。两种分支都需要保留，因为融合和匹配损失要求两路输出。

## 迭代执行语义

每次模型 forward 中，容器按 YAML `layers` 顺序执行完整图一次：

1. `DataTransform` 从 `state.T` 读取当前外参，将图像和点云转成 FV/BEV 表征。
2. `FeatureExtractor` 输出四组特征。
3. FV 和 BEV 两个 `FeatureMatching` 分支分别计算匹配特征及监督输出。
4. `SelectiveFusion` 融合两视角匹配特征。
5. `RegressionHead` 产生增量外参，容器更新 `T = T @ T_inc`。
6. 若 `model.iterations > 1`，使用更新后的 T 从第 1 步重新执行层图。

跨迭代的 LSTM hidden 状态仍由容器传递。训练期传入 `gt_T` 时，容器按每一步累计标定损失与匹配损失：`loss = loss_calib + beta * loss_matching`。这些是模型行为约束，不作为可随意串联的普通 YAML 层。`RCAutoCalib` 仍是最外层模型容器，但 6 个功能模块的顺序、分支和 tensor 来源由 YAML 表达。

## 参数覆盖与调用

使用默认 YAML：

```python
from yololite.nn import build_rc_autocalib_model

model = build_rc_autocalib_model()
```

传入自定义结构 YAML：

```python
model = build_rc_autocalib_model("cfg/rc_autocalib.yaml")
```

运行时 dict（如训练入口根据数据尺寸生成相机内参）会加载默认结构 YAML，再覆盖相应参数，不会把结构切回 Python 硬编码：

```python
runtime_cfg = {
    "C": 64,
    "hidden": 64,
    "img_size": (256, 456),
    "bev_size": (200, 200),
    "cam_K": [[300.0, 0.0, 228.0], [0.0, 300.0, 128.0], [0.0, 0.0, 1.0]],
    "pretrained_semantic": False,
    "use_3d_matcher": False,
}
model = build_rc_autocalib_model(runtime_cfg)
```

若 dict 中包含 `layers`，它作为完整模型 YAML 使用；也可将 `model`、`parameters`、`layers` 三部分放进 dict。实际预训练深度模型对象不能序列化到 YAML，可通过运行时 dict 的 `depth_encoder`、`depth_metric` 注入。

## 校验规则与当前边界

构建时会检查每层四元组格式、`repeats`（当前顶层模块只接受 1）、模块名、`args` 映射、重复分支角色，以及六个必需角色是否齐全。非法层连接、引用不存在的输出键会在构建或前向时报错，而不是静默退回旧拓扑。

本次 YAML 驱动范围是论文复现说明中的五个顶层功能模块，FV/BEV 匹配因实例不同会在 YAML 中出现两次。二级模块（MCA、MatchHead、主干、SKNet 注意力、LSTM 单元等）仍由各顶层类内部创建；修改二级内部拓扑需要扩展对应模块的 `args` 构造接口，当前并未将所有二级层拆成 YAML 节点。重复层堆叠也不适用这些多输入顶层模块，故当前要求 `repeats: 1`。

## 相关文件

- 报告索引：[report/README.md](../README.md)
- 默认结构与参数：[cfg/rc_autocalib.yaml](../../cfg/rc_autocalib.yaml)
- YAML 解析与顶层模块装配：[nn/modules/rc_autocalib.py](../../nn/modules/rc_autocalib.py)
- 公共构建入口：[nn/tasks.py](../../nn/tasks.py)
- YOLO 单输入模型示例：[cfg/yolo26.yaml](../../cfg/yolo26.yaml)

当前实现已包含可观测性评估、运动去畸变、手眼/BA 初始化、跨帧状态机、滑窗和周期校正，并可由 YAML profile 控制启停。容器会返回 `deskew_out`、`obs_out`、`state_out`、`init_out`、`refiner_out`、`delta_T`、`can_output` 与 `T_final`；状态机可阻断或重初始化跟踪，但不能把本次缺失逐点时间戳、LIO/BA 后端或真实厂外 IMU 外参的结果声明为已验证精度。完整未知外参在线初始化和周期全局校正仍需逐点扫描时间、跨帧关联和可用 LIO/BA 后端，不能仅通过 YAML 开关产生真实收敛结果。
