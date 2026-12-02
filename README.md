# RC-AutoCalib（IMU 升级版）

本项目在保留五模块 YAML 层图（`DataTransform` / `FeatureExtractor` / `FeatureMatching` / `SelectiveFusion` / `RegressionHead`）的前提下，补齐了 IMU 预积分、时间同步、运动去畸变、可观测性评估、多帧初始化、跨帧状态机、滑窗和周期全局校正，并按“在线初始化 → 在线跟踪 → 周期全局校正”状态机调度。

## 目录结构

```text
yololite/
├── main.py                       # 训练/推理入口
├── cfg/
│   ├── rc_autocalib.yaml         # 默认层图与分层配置
│   ├── rc_autocalib_experiment.yaml
│   ├── rc_autocalib_train.yaml   # 训练 profile（可直接改训练超参）
│   └── rc_autocalib_deploy.yaml  # 部署/full profile
├── data/                         # 数据读取与预处理
├── nn/                           # 网络与算法模块
├── report/                       # 文档与算法解析
├── train/                        # 数据与预处理样本
└── utils/                        # 配置、日志、可视化
```

## 环境

```bash
conda activate yolo26deep
```

若 conda 未初始化，可直接使用：

```bash
PY=/home/yflzh/miniconda3/envs/yolo26deep/bin/python
```

## 快速开始

以下命令从父目录 `/media/yflzh/sdb00/Semi-Supervised-Project` 执行：

```bash
cd /media/yflzh/sdb00/Semi-Supervised-Project
PY=/home/yflzh/miniconda3/envs/yolo26deep/bin/python
```

### 1. 仅用 YAML 配置训练

`cfg/rc_autocalib_train.yaml` 现在包含 `train`、`data`、`parameters`、`model`、`loss` 段。可直接在其中修改 `steps`、`epochs`、`batch_size`、`img_h/img_w`、`fv_max_tokens`、`C/hidden`、损失权重等，无需改 `main.py`。

```bash
$PY yololite/main.py \
  --data-dir /media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed \
  --model-config cfg/rc_autocalib_train.yaml \
  --name exp1
```

CLI 显式参数优先于 YAML，例如：

```bash
$PY yololite/main.py \
  --data-dir /media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed \
  --model-config cfg/rc_autocalib_train.yaml \
  --steps 10 --img-h 160 --img-w 288 \
  --name exp2
```

### 2. Full profile（在线初始化 + 全局校正）

```bash
$PY yololite/main.py \
  --data-dir /media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed \
  --model-config cfg/rc_autocalib_deploy.yaml \
  --steps 5 --epochs 1 --batch-size 2 \
  --img-h 128 --img-w 224 --fv-max-tokens 64 \
  --no-lidar-gt --no-visualize \
  --name deploy_smoke
```

### 3. 旧 smoke 路径（无 IMU）

```bash
$PY yololite/main.py \
  --mode smoke \
  --data-dir /media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/train_old \
  --steps 1 --epochs 1 --batch-size 2 \
  --img-h 128 --img-w 224 --fv-max-tokens 64 \
  --no-visualize \
  --name smoke_legacy
```

### 4. 语法与算法冒烟

```bash
cd /media/yflzh/sdb00/Semi-Supervised-Project/yololite
PY=/home/yflzh/miniconda3/envs/yolo26deep/bin/python
$PY -m py_compile main.py nn/modules/rc_autocalib.py nn/modules/rc_autocalib_imu.py nn/modules/rc_autocalib_submodules.py
$PY -c "import yaml; [yaml.safe_load(open(p)) for p in ['cfg/rc_autocalib.yaml','cfg/rc_autocalib_train.yaml','cfg/rc_autocalib_deploy.yaml']]; print('OK')"
```

更完整的模块级算法命令见 [`report/IMU改进模型算法解析.md`](report/IMU改进模型算法解析.md)。

## 配置优先级

```text
CLI 显式参数
  > --model-config 指定 YAML 的 train/data/perturb 段与 model/loss/parameters 段
  > cfg/rc_autocalib_experiment.yaml
  > cfg/rc_autocalib.yaml 默认值
```

- `train.steps` 是全局 step 上限：`0` 才按 `epochs` 跑满；例如 `2` 会在第 2 步提前停止。训练 profile 默认已设为 `0`。
- `--model-config` 中未写的模型参数由 `cfg/rc_autocalib.yaml` 补齐。
- 数据相关运行时字段（`img_size`、`cam_K`、`bev_size` 等）默认由数据/CLI 推导；若 YAML 显式写了 `parameters.cam_K` 等字段，则以 YAML 为准。
- 日志中的 `config:` 是实验配置路径，`model config:` 是实际生效的 profile 路径。

## 初始外参、回退日志与可视化

- 预处理样本 `meta.json` 中的 `T_init` 是当前 `gt_T` 叠加扰动的训练初值；`gt_T` 用于训练损失和可视化指标。当前数据**不是**未知外参的独立标定数据。
- 数据加载器和模型已允许 `T_init` 缺失：会以单位阵启动并记录 `identity_init_fallback`；但只有在线初始化通过门控后才输出可信 `T_final`。纯部署可直接调用 `model(image, radar, None, imu_seq=..., imu_ts=..., cam_ts=...)`。
- 训练日志按 epoch 汇总：每个 epoch 输出一条 `epoch summary` JSON，包含平均损失、`can_output`、`imu_used`、`imu_prior_active`、状态分布及 `time_sync_fixed_offset`、`deskew_frame_fallback`、`output_gated` 等回退码计数；`results.csv` 也按 epoch 记录。跑通日志不等于收敛成功。
- `visualize: true` 时训练结束自动在 `<run_dir>/vis` 输出可视化，若失败会直接报错而不再静默跳过。显示点云会自动从采集序列读取原始 PCD 全量（本批约 84713 点），模型输入仍用抽稀后的 `radar.npy`（4096 点）。支持 `sample_dirs`、IMU 和 `--pcd-dir` 的独立可视化入口：

```bash
cd /media/yflzh/sdb00/Semi-Supervised-Project
PY=/home/yflzh/miniconda3/envs/yolo26deep/bin/python
$PY yololite/visualize_calib.py \
  --data-dir /media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed \
  --init yololite/runs/calib/viz_auto/weights/init.pt \
  --trained yololite/runs/calib/viz_auto/weights/last.pt \
  --out yololite/runs/calib/viz_auto/vis \
  --model-config cfg/rc_autocalib_train.yaml \
  --layout sample_dirs --sample 1795684153800 \
  --display-points 0 --pcd-dir train/xhf003_202611261709_m/output/lidar/lidar_fairy_top
```

## 输出契约

模型返回 `T_final`、`T_pred`、`T_steps`、`delta_T`、`state`、`can_output` 与诊断字典。`strict_output=true` 且 `can_output=False` 时 `T_final=None`，调用方必须判空，不能把 `None` 当单位阵：

```python
out = model(image, radar_pc, T_init,
            imu_seq=imu_seq, imu_ts=imu_ts, cam_ts=cam_ts)
if out["T_final"] is None:
    ...  # 沿用上一有效外参或触发重初始化
```

## 文档

- [报告索引](report/README.md)
- [IMU 改进模型算法解析](report/IMU改进模型算法解析.md)（核心算法、示例代码、已验证命令）
- [IMU 模型结构改进报告](report/模型结构/IMU模型结构改进报告.md)
- [IMU 数据预处理说明](report/前处理/IMU数据预处理说明.md)
- [YAML 驱动说明](report/模型结构/自标定算法网络结构yaml驱动说明.md)

## 当前边界

- PCD 无逐点时间戳，去畸变走 `frame`/常速度回退。
- 未接入真实 FAST-LIO/LIO-SAM、Ceres/g2o 后端，`GlobalRefiner` 无后端时返回 `lio_failed`。
- 缺少厂外相机-IMU/雷达-IMU 外参时不会声明绝对外参初始化成功。
- 单序列 80 个样本只用于数据通路和冒烟验证，不代表端到端精度或泛化能力。
