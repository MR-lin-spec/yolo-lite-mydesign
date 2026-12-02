# 相机、LiDAR 与 IMU 序列预处理说明

## 1. 适用数据

本说明对应采集序列：

```text
train/xhf003_202611261709_m/
├── metadata.yaml
├── extrinsics.json
└── output/
    ├── camera/camera_h120ua_front/<13位毫秒时间戳>.jpeg
    ├── imu/<13位毫秒时间戳>.json
    └── lidar/lidar_fairy_top/<13位毫秒时间戳>.pcd
```

目录实测有 90 张 H120 前相机图像、94 个 IMU JSON、80 帧 `lidar_fairy_top` PCD。IMU JSON 含 `gyro{x,y,z}`、`acc{x,y,z}` 和 `imu_status`，没有内嵌时间戳；程序从 13 位文件名解析毫秒时间戳并转换为秒。当前 94 个 IMU 样本均为 `imu_status=17`，文件时间间隔中位数约 0.1 秒（约 10 Hz）。LiDAR PCD 为 binary，字段包含 `x,y,z,rgb,ring,intensity`。

相机文件实际分辨率为 1920×1536，内参文件声明 1920×1080；默认前处理裁掉下方区域，保留顶部 1080 行，并将裁剪后的图像尺寸写进样本元数据。

## 2. 外参来源和坐标方向

程序读取 `train/extrinsics.json` 中的 `camera_h120ua_front` 与 `lidar_fairy_top` 两个位姿，用 `T_camera_lidar = inverse(T_reference_camera) @ T_reference_lidar` 构造 LiDAR→相机矩阵。运行时逐项与 `lidar_fairy_top-to-camera_h120ua_front-extrinsic.json` 比较；本数据两者最大绝对差约 `4.4e-11`。

模型输入点云保留 LiDAR 原始坐标系；`gt_T` 是 LiDAR→相机外参；`T_init` 默认是 `gt_T` 叠加可复现小扰动。另存的 `lidar.npy` 是用 `gt_T` 变换到相机系的辅助点云。

**重要限制**：采集目录没有毫米波 Radar 传感器数据；`lidar_fairy_top` 是 LiDAR。输出为兼容现有 `radar` 张量字段而使用 `radar.npy` 文件名，`meta.json` 和 manifest 明确标为 `pointcloud_kind: lidar`。模型在这批数据上运行属于 LiDAR 输入适配/管线验证，不代表 Radar-LiDAR 外参，也不是未知 LiDAR-Camera 外参的独立估计，因为现有静态外参被用于生成训练标签。

## 3. 运行预处理

在项目根目录执行：

```bash
conda activate yolo26deep
python -m yololite.data.preprocess_imu_sequence \
  --sequence-dir train/xhf003_202611261709_m \
  --output-dir train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed \
  --calibration-dir train \
  --camera-name camera_h120ua_front \
  --lidar-name lidar_fairy_top \
  --max-sync-delta-ms 50 \
  --imu-window-sec 0.5 \
  --imu-samples 6 \
  --gravity-axis 1 \
  --gravity-sign -1 \
  --crop-height 1080 \
  --max-points 4096 \
  --seed 23
```

相机与 LiDAR 通过最近邻时间戳一对一匹配，每对时间差必须小于 `max-sync-delta-ms`。IMU 只接纳指定状态码的数据；对每个相机时刻取前 `imu-window-sec` 秒，按均匀时间网格插值成固定 `imu-samples` 个样本。窗口未被 IMU 序列完整覆盖的帧会写入 `manifest.json::skipped`，不会生成不完整样本。

`gravity-sign=-1` 是根据本批 IMU 静止数据 `acc.y≈-9.83 m/s²` 选定的符号。若换车或换 IMU 安装方向，应重新核实坐标系、静止重力方向、轴顺序和单位，不要盲目复用。

## 4. 输出样本结构

每个可用相机时刻一个目录：

```text
rc_autocalib_imu_preprocessed/
├── manifest.json
└── <timestamp>/
    ├── image.jpg       # 裁剪后相机图像
    ├── radar.npy       # LiDAR 原坐标系点云 (N,4)，兼容既有模型读取键
    ├── lidar.npy       # 标签外参变换到相机系的 LiDAR xyz (N,3)
    ├── imu.npz         # imu_seq(T,6)、imu_ts(T)、cam_ts(1)
    └── meta.json       # cam_K、T_init、gt_T、同步信息、传感器身份
```

IMU 通道固定为 `[wx, wy, wz, ax, ay, az]`，角速度单位 rad/s、加速度单位 m/s²，`imu_ts` / `cam_ts` 使用 Unix 秒。`manifest.json` 汇总匹配数、跳过原因、IMU 状态计数、外参矩阵和样本名。

本次序列运行结果：匹配并写出 80 个样本、0 个跳过；94 条 IMU 数据的状态码均为 17。

## 5. 模型训练

预处理样本目录遵循现有 `sample_dirs` 格式，可交由 `main.py` 读取。训练入口已扩展为载入 `imu.npz` 并向模型传递 `imu_seq`、`imu_ts`、`cam_ts`；构建模型时启用固定时间同步、IMU 预积分及回归先验，重力轴按本设备设为负 Y。

```bash
conda activate yolo26deep
python main.py \
  --data-dir train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed \
  --mode dataset \
  --layout sample_dirs \
  --steps 20
```

现在也可以用分层 profile 直接构建模型：

```bash
conda activate yolo26deep
python main.py \
  --data-dir train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed \
  --mode dataset --layout sample_dirs \
  --model-config cfg/rc_autocalib_train.yaml \
  --steps 2 --clip-len 5 --img-h 128 --img-w 224 --fv-max-tokens 64
```

`--model-config` 选择 `cfg/rc_autocalib_train.yaml`（预积分+观测评估+新增损失）或 `cfg/rc_autocalib_deploy.yaml`（在线初始化+状态机+周期校正）；`--clip-len` 按时间排序分组，但滑窗仍按每次 forward 累积一帧。`train.steps` 是全局上限，`0` 才按 `epochs` 跑满，训练 profile 默认已改为 `0`。训练日志按 epoch 汇总，不再逐步打印：每个 epoch 输出一条 `epoch summary` JSON，包含平均损失、`can_output`、`init_status`、`refiner_status`、`imu_used`/`imu_prior_active` 以及回退码计数；`results.csv` 也按 epoch 记录。

当前训练目标仍依赖静态 `gt_T`（`meta.json` 中 `gt_T` 是 LiDAR→相机真值，`T_init` 是它叠加可复现小扰动后的值，见样例 `1795684153800/meta.json` 的 `perturbation` 字段）。因此这批样本训练的是“标签附近的修正”，**不是未知外参的独立估计**。数据加载器与模型现已允许 `T_init` 缺失：缺 `meta.json::T_init` 时数据侧返回 `None`，模型以单位阵启动并记录 `identity_init_fallback`；但 `gt_T` 仍用于训练损失，`cam_K` 仍从 `meta.json` 读取。纯部署可绕过数据集直接调用 `model(image, radar, None, imu_seq=..., imu_ts=..., cam_ts=...)`。

`ObservabilityAssessor` 已接收匹配内点率、信息矩阵条件数与迭代收敛量，`strict_output=true` 且 `can_output=False` 时 `T_final=None`；训练 profile 为便于可视化使用 `strict_output=false`，会记录 `output_gated`/`strict_output_disabled` 并继续带出 `T_pred`。`MotionCompensator` 已实现逐点/逐环/帧级插值，但当前 PCD 没有 `point_ts`，训练 profile 走 `frame` 模式与常速度回退；`MultiFrameInitializer` 已实现 LIO 退化、手眼闭式解与 BA 精化，但没有厂外相机-IMU/雷达-IMU 外参或真实跨模态对应时会返回 `insufficient_*`，不会输出可信绝对外参；`GlobalRefiner` 无后端/匹配时返回 `lio_failed`。

每个 epoch 的 `epoch summary` 会汇总 `identity_init_fallback`、`time_sync_fixed_offset`、`time_sync_invalid`、`imu_preintegration_invalid`、`imu_prior_zeroed`、`deskew_frame_fallback`、`initializer_rejected`、`refiner_fallback`、`output_gated`、`strict_output_disabled` 等回退码的出现次数，并保留各类首次出现的原因，便于区分“跑通”与“真正收敛”。

训练在 `visualize: true` 时会自动用所选样本生成可视化到 `<run_dir>/vis`，包含投影对比、BEV、迭代曲线、指标表和 `11_runtime_diagnostics.png`；旧可视化入口 `visualize_calib.py` 现在也支持 `--layout sample_dirs --sample <时间戳>` 与 `--model-config`。单序列 80 个样本只适合数据通路和小规模冒烟验证，不足以说明泛化标定能力或端到端精度。
