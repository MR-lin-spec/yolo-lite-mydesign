# IMU 改进模型算法解析

本文解释当前 `RC-AutoCalib` IMU 升级版的核心算法、调用接口和可复制验证命令。实现代码集中在：

- `nn/modules/rc_autocalib_imu.py`：N1~N8 算法模块与 `SO(3)/SE(3)` 工具。
- `nn/modules/rc_autocalib.py`：容器状态机、分层 YAML 装配、`CalibrationLoss`。
- `cfg/rc_autocalib.yaml`、`cfg/rc_autocalib_train.yaml`、`cfg/rc_autocalib_deploy.yaml`：profile 与超参。

坐标约定：`T_cam_imu` 把相机系点变到 IMU 系，`T_radar_imu` 把雷达系点变到 IMU 系，因此雷达→相机外参为 `inverse(T_cam_imu) @ T_radar_imu`。IMU 通道为 `[wx,wy,wz,ax,ay,az]`，角速度 rad/s、加速度 m/s²、时间戳秒。

---

## 1. 总体数据流

```text
Image_t / PC_t / IMU窗口 / 时间戳
        │
        ├─ TimeSyncAligner   时间戳校验、可选旋转相关估 offset
        ├─ IMUPreintegrator  中值积分 dR/dp/dv + 静止零偏 + 协方差
        ├─ MotionCompensator 逐点/逐环/帧级去畸变
        ├─ SlidingWindowBuffer 多帧缓存与里程/停车触发量
        │
        ├─ UNINIT/online → MultiFrameInitializer（LIO退化 + 手眼 + BA）
        ├─ TRACKING      → 五模块 YAML 层图 + IMU 先验 + obs 门控
        ├─ 触发条件      → GlobalRefiner（后端/BA 候选 + 残差拒收）
        └─ TemporalStateManager → can_output / T_final / delta_T
```

容器输出：`T_final`（`strict_output=true` 且不可输出时为 `None`）、`T_pred`、`T_steps`、`delta_T`、`state`、`can_output`、`loss/loss_dict` 及各诊断字典。

---

## 2. 核心算法

### 2.1 `SO(3)/SE(3)` 基础

旋转向量到矩阵用 Rodrigues 公式，小角度用二阶/三阶泰勒展开避免除零：

```python
# nn/modules/rc_autocalib_imu.py
def _so3_exp(rotation_vector):
    angle = rotation_vector.norm(dim=-1, keepdim=True)
    axis_skew = _skew(rotation_vector)
    a = sin(angle) / angle          # angle→0 时取 1 - angle²/6
    b = (1 - cos(angle)) / angle²   # angle→0 时取 1/2 - angle²/24
    return I + a * axis_skew + b * (axis_skew @ axis_skew)
```

`_so3_log` 从旋转矩阵的斜对称部分恢复旋转向量，`_invert_T`/`_compose_T` 处理齐次变换，`_transform_points` 支持单个 4×4 变换和逐点 `(B,N,4,4)` 变换。

### 2.2 N1：IMU 中值预积分

对窗口 `[t_start, t_end]` 先按时间戳线性插值到统一采样点，再逐段积分：

\[
\omega_i=\frac{\omega_i+\omega_{i+1}}{2}-b_g,\quad
a_i=\frac{a_i+a_{i+1}}{2}-b_a
\]

\[
a_i^{(0)}=dR\cdot a_i-g\hat e_{axis},\quad
dp\leftarrow dp+dv\,\Delta t+\tfrac12 a_i^{(0)}\Delta t^2
\]

\[
dv\leftarrow dv+a_i^{(0)}\Delta t,\quad
dR\leftarrow dR\cdot \exp(\omega_i\Delta t)
\]

`valid` 要求时间戳严格递增、窗口被覆盖且时长不超过 `max_preint_sec`。静止段用尾部窗口的角速度/加速度标准差判定，只有静止时才把均值写入 `bg/ba`，避免把运动当零偏。协方差为对角近似：

```python
from yololite.nn.modules import IMUPreintegrator
import torch

B, T = 2, 6
imu_ts = torch.stack([torch.linspace(0, 0.5, T)] * B)
imu_seq = torch.randn(B, T, 6) * 0.01
pre = IMUPreintegrator(gravity_axis=1, gravity_sign=-1.0, max_preint_sec=0.5)
out = pre(imu_seq, imu_ts, t_start=torch.full((B,), 0.4),
          t_end=torch.full((B,), 0.5))
# out: dR(B,3,3), dp(B,3), dv(B,3), valid(B), static(B), cov(B,6,6)
```

### 2.3 N2：时间同步与旋转相关 offset 估计

`estimate_offset=True` 且提供 `rot_seq_cam`/`rot_seq_lidar` 时，在 `[-max_offset, max_offset]` 网格上搜索 offset。对每个候选：

1. 把相机/雷达时间平移候选 offset。
2. 在 IMU 时间戳上插值角速度。
3. 计算视觉/雷达旋转速率序列与 IMU 角速度的零均值归一化相关：
\[
\rho=\frac{\sum (x-\bar x)(y-\bar y)}{\sqrt{\sum(x-\bar x)^2}\sqrt{\sum(y-\bar y)^2}}
\]
4. 取相关最大的候选作为 `offset_cam_imu`。

未提供旋转序列时退化为 `clock_offset_init`，`sync_valid` 只检查单调、覆盖和 offset 界限：

```python
from yololite.nn.modules import TimeSyncAligner

sync = TimeSyncAligner(max_offset=0.1, estimate_offset=True, rot_corr_min=0.6)
sync_out = sync(cam_ts=torch.rand(B, 1) + 1.7e9,
                imu_ts=torch.rand(B, 6) + 1.7e9,
                imu_seq=imu_seq,
                rot_seq_cam=torch.randn(B, 1, 3))
# sync_out: cam_ts_aligned, offset_cam_imu, rot_corr, sync_valid
```

> 本批数据没有视觉/LiDAR 旋转序列，实际仍走固定 offset；相关搜索已实现但未在数据上验证。

### 2.4 N3：扫描运动去畸变

把每个点从采集时刻补偿到参考时刻：

\[
\alpha_i=\frac{t_i-t_{scan}}{sweep\_duration}\in[0,1]
\]

\[
T_{rel,i}=\begin{bmatrix}\exp(\omega\alpha_i)&dp_{frame}\alpha_i\\0&1\end{bmatrix},\quad
p_i^{ref}=T_{rel,i}p_i
\]

`per_point` 用逐点 `alpha`，`per_ring` 按线束量化 `alpha`，`frame` 用帧级近似。若提供 `T_imu_radar`，链式变换为 `inv(Tir) @ T_rel @ Tir`。无 `point_ts` 时走常速度回退并置 `used_fallback=True`：

```python
from yololite.nn.modules import MotionCompensator

pc = torch.randn(B, 32, 4)       # x,y,z,intensity
point_ts = torch.rand(B, 32) * 0.1
deskew = MotionCompensator(mode="per_point")
d = deskew(pc, point_ts=point_ts, dR_frame=out["dR"], dp_frame=out["dp"])
# d["radar_pc_deskewed"] (B,32,4), d["deskew_valid"], d["used_fallback"]
```

### 2.5 N4：可观测性评估

综合分：

\[
s=w_r\frac{\sum\|\log dR\|}{min_{rot}}+w_t\frac{\sum\|dp\|}{min_{trans}}
+w_m\frac{inlier}{min_{match}}+w_c\left(1-\frac{cond(H)}{max_{cond}}\right)
\]

各项先裁剪到 `[0,1]` 再加权。`can_output` 是硬门控：

```text
can_output = excited & match_ok & cond_ok & converged & sync_ok & deskew_ok & keyframe_ok
```

`converged` 由最后两次迭代外参增量的旋转/平移范数判断；失败时 `failure_reason` 给出 `insufficient_motion`、`low_match`、`ill_conditioned`、`not_converged` 等原因。门控后的 `T_final=None`，调用方必须判 `None`。

### 2.6 N5：多帧初始化（LIO 退化 + 手眼 + BA）

**LIO 退化**：相邻关键帧用 IMU 预积分得车体相对运动 `A`，用点到点 ICP 得传感器相对运动 `B`；真实 LIO 后端可通过 `lio_backend` 或 `lio_backend_out={"A","B"}` 注入。

**手眼 `AX=XB`**：两步法先解旋转。令 `ra=log(R_A)`、`rb=log(R_B)`，

\[
S=\sum r_a r_b^\top,\quad D=\sum r_b r_b^\top+\epsilon I,\quad
R_X=\mathrm{proj}_{SO(3)}(S D^{-1})
\]

再解平移：

\[
(R_A-I)t_X=R_X t_B-t_A
\]

用正规方程并在 batch 上最小二乘。

**BA 精化**：状态 `x=[δξ(6), time_offset]`，流形更新 `T←exp(δξ)T`。残差为重投影 `π(K T p)-u`，可选点面残差；数值雅可比、Huber 式权重、LM 求解：

\[
(H+\lambda I)\delta=-J^\top W r,\quad H=J^\top WJ
\]

信息矩阵 `H` 同时交给 N4 计算条件数。当前无逐点时间时 `time_offset` 保持状态接口但不真正参与投影残差。

```python
from yololite.nn.modules import MultiFrameInitializer

init = MultiFrameInitializer(min_window=5, use_hand_eye=True,
                             use_bundle_adjustment=True)
init_out = init(radar_pc_window, imu_seq, imu_ts, cam_ts, obs_out,
                T_cam_imu_factory=Tc, T_radar_imu_factory=Tr,
                matches={"p_sensor": pts, "u_img": uv}, cam_K=K)
# init_out: T_init, T_init_valid, init_status, quality{reproj_res, cond_number,...}
```

### 2.7 N6：跨帧状态机

状态：`UNINIT=0 / INITIALIZING=1 / TRACKING=2 / NEED_REINIT=3`。

关键物理约束：

```python
T_init_current = T_init_new if T_init_new is not None else T_pred_prev
# dT_imu 只用于 smooth_weight / 触发，绝不乘进外参
```

`drift_est` 由当前外参与初始化 baseline 的相对变换求出；`can_output=False` 或匹配内点率过低连续 `reinit_consecutive_frames` 帧后转 `NEED_REINIT`。`hidden` 由模块保存并在下一次 forward 复用。YAML `state_machine.args.transitions` 可覆盖漂移阈值和连续帧数。

### 2.8 N7：周期全局校正

触发条件为累计里程、窗口时间跨度、停车或回环；`min_interval_s` 限制两次校正间隔。候选来源优先级：`backend_out["T_refined"]` > `matches+cam_K` 的 BA > `lio_backend`。残差门控：

\[
\Delta T=T_{pred}^{-1}T_{cand},\quad
\text{accept}= (\|\log \Delta R\|\le accept\_rot)\land
(\|\Delta t\|\le accept\_trans)\land \neg too\_far
\]

拒绝时保持 `T_pred` 不变，状态为 `rejected`；无后端/匹配时为 `lio_failed`。

### 2.9 N8：滑动窗口

`push()` 按 `keyframe_stride` 抽样并累加时间戳里程；`get_window(K, mode, t_start, t_end)` 返回带 batch 维的字典；`get_imu_window` 返回时间范围内的 IMU 窗口；`is_stopped` 判断停车。容器每帧 `push` 一次，`get_window` 结果供初始化器和校正器使用。

### 2.10 训练损失

```text
L = L_calib + beta·L_matching
  + lambda_smooth · L_smooth(prev_T_pred, T_pred, smooth_weight)
  + lambda_init   · L_init(reproj_res, point_plane_res, 1-inlier_ratio)
  + lambda_obs    · L_obs((1-observability)·‖Δt‖)
  + lambda_deskew · L_deskew(used_fallback)
```

`L_smooth` 用旋转角+平移范数；`smooth_weight` 由 IMU 运动幅度和可观测性共同给出，运动越大、观测越差，越减小对外参变化的惩罚。

### 2.11 容器伪代码

```python
for frame in stream:
    sync = time_sync_aligner(cam_ts, imu_ts, ...)
    imu = imu_preintegrator(imu_seq, imu_ts, t_start, t_end)
    pc  = motion_compensator(radar_pc, point_ts, dR_frame=imu["dR"], ...)
    window.push({...})

    if init_mode == "online" and state in (UNINIT, NEED_REINIT):
        init_out = initializer(window.get_window(), obs_out, ...)
        if init_out["T_init_valid"].all():
            T = init_out["T_init"]

    for _ in range(iterations):          # YAML 层图：五模块
        T = T @ regression_head(...)["T_inc"]

    obs_out = observability_assessor(..., T_steps=T_steps)
    state_out = state_manager(T_pred_prev=T, obs_out=obs_out, ...)

    if trigger_ready:
        refiner_out = global_refiner(T_pred=T, ...)
        T = refiner_out["T_refined"]

    can_output = obs_out["can_output"] & state_out["should_output"]
    T_final = T if (not strict_output or can_output.all()) else None
    delta_T = T @ inv(T_base)
```

---

## 3. 已验证可复制运行命令

以下命令在 `yolo26deep` 环境实测通过。把 `PY` 设为解释器路径，避免 conda 初始化差异。

### 3.1 语法与配置检查

```bash
cd /media/yflzh/sdb00/Semi-Supervised-Project/yololite
PY=/home/yflzh/miniconda3/envs/yolo26deep/bin/python
$PY -m py_compile main.py nn/modules/rc_autocalib.py nn/modules/rc_autocalib_imu.py nn/modules/rc_autocalib_submodules.py
$PY -c "import yaml; [yaml.safe_load(open(p)) for p in ['cfg/rc_autocalib.yaml','cfg/rc_autocalib_train.yaml','cfg/rc_autocalib_deploy.yaml']]; print('OK')"
```

预期输出：`OK`。

### 3.2 模块级算法冒烟（预积分 + 同步 + 去畸变 + 滑窗）

```bash
cd /media/yflzh/sdb00/Semi-Supervised-Project
PY=/home/yflzh/miniconda3/envs/yolo26deep/bin/python
$PY -c "import sys,torch; sys.path.insert(0,'.'); from yololite.nn.modules import IMUPreintegrator,TimeSyncAligner,MotionCompensator,SlidingWindowBuffer; B,T=2,6; ts=torch.stack([torch.linspace(0,0.5,T)]*B); seq=torch.randn(B,T,6)*0.01; p=IMUPreintegrator(bias_estimation=False); out=p(seq,ts,torch.full((B,),0.4),torch.full((B,),0.5)); s=TimeSyncAligner(estimate_offset=True); so=s(ts[:,-1:],ts,rot_seq_cam=torch.randn(B,1,3)); m=MotionCompensator(mode='per_point'); pc=torch.randn(B,32,4); pt=torch.rand(B,32)*0.1; d=m(pc,point_ts=pt,dR_frame=out['dR'],dp_frame=out['dp']); w=SlidingWindowBuffer(); w.push({'cam_ts':ts[:,-1],'imu_ts':ts,'imu_seq':seq}); print('preint',tuple(out['dR'].shape),tuple(out['dp'].shape),'sync',so['sync_valid'].tolist(),'deskew',tuple(d['radar_pc_deskewed'].shape),'window',len(w))"
```

实测输出形如：

```text
preint (2, 3, 3) (2, 3) sync [False, False] deskew (2, 32, 4) window 1
```

`sync=False` 是随机旋转序列相关性不足导致的正确拒收，不是异常。

### 3.3 真实预处理数据：训练 profile（2 步）

数据目录：`train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed`（80 个样本）。

```bash
cd /media/yflzh/sdb00/Semi-Supervised-Project
PY=/home/yflzh/miniconda3/envs/yolo26deep/bin/python
$PY yololite/main.py \
  --data-dir /media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed \
  --mode dataset --layout sample_dirs \
  --steps 2 --epochs 100 --batch-size 2 \
  --img-h 128 --img-w 224 --fv-max-tokens 64 \
  --no-lidar-gt --no-visualize \
  --model-config cfg/rc_autocalib_train.yaml \
  --name smoke_updated
```

预期日志包含每个 epoch 一条汇总：

```text
epoch summary {"epoch":1, "batches":2, "loss":..., "loss_obs":≈0.23,
  "loss_deskew":1.0, "can_output":0.0, "imu_used":true,
  "imu_prior_active":true, "fallback_counts":{...}}
done.
```

`can_output=0` 表示当前弱激励数据未通过可观测性门槛。训练 profile 的 `strict_output=false` 会记录 `output_gated`/`strict_output_disabled` 并继续带出 `T_pred` 供可视化；部署 profile 的 `strict_output=true` 会令 `T_final=None`。

### 3.4 真实预处理数据：full profile（5 帧连续，触发初始化）

```bash
cd /media/yflzh/sdb00/Semi-Supervised-Project
PY=/home/yflzh/miniconda3/envs/yolo26deep/bin/python
$PY yololite/main.py \
  --data-dir /media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed \
  --mode dataset --layout sample_dirs \
  --steps 5 --epochs 1 --batch-size 2 \
  --img-h 128 --img-w 224 --fv-max-tokens 64 \
  --no-lidar-gt --no-visualize \
  --model-config cfg/rc_autocalib_deploy.yaml \
  --name smoke_deploy
```

预期关键日志（按 epoch 汇总，status 为该 epoch 内各 step 的分布）：

```text
epoch summary {"epoch":1, "init_status":{"insufficient_keyframes":4,
  "insufficient_excitation":1}, "refiner_status":{"not_triggered":1,
  "lio_failed":4}, "fallback_counts":{...}}
done.
```

含义：滑窗累积到第 5 帧后初始化器实际调用手眼求解；数据激励不足所以不输出绝对外参；无 LIO/BA 后端所以校正器返回 `lio_failed`，没有伪造校正成功。

### 3.5 旧 smoke 路径回退验证（无 IMU）

```bash
cd /media/yflzh/sdb00/Semi-Supervised-Project
PY=/home/yflzh/miniconda3/envs/yolo26deep/bin/python
$PY yololite/main.py \
  --mode smoke \
  --data-dir /media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/train_old \
  --steps 1 --epochs 1 --batch-size 2 \
  --img-h 128 --img-w 224 --fv-max-tokens 64 \
  --no-visualize \
  --name smoke_legacy
```

预期：

```text
can_output=1.0 init_status=none refiner_status=none
done.
```

说明无 IMU 时门控自动放行，旧训练/推理路径未回归。

---

## 4. 输出消费契约

```python
out = model(image, radar_pc, T_init,
            imu_seq=imu_seq, imu_ts=imu_ts, cam_ts=cam_ts)
if out["T_final"] is None:
    # 沿用上一有效外参或触发重初始化；严禁把 None 当单位阵
    ...
else:
    T = out["T_final"]
delta = out["delta_T"]      # T_pred @ inv(T_base)
```

`B>1` 时用 `can_output` 逐样本掩码更新下游标定库。

---

## 5. 初始外参依赖与回退审计

读取 `1795684153800/meta.json` 后可以确认：本批样本的 `T_init` 是 `gt_T` 叠加 `perturbation` 字段给出的旋转/平移扰动，不是独立测得的外参初值；`gt_T` 是 LiDAR→相机静态外参真值，且用于训练损失与可视化指标。因此：

- **训练**：仍依赖 `meta.json` 的 `cam_K` 和 `gt_T`；`T_init` 现在可选，缺失时数据侧返回 `None`，模型用单位阵并记录 `identity_init_fallback`。
- **前向/部署**：可以只给 `image`、`radar_pc`、`imu_seq`、`imu_ts`、`cam_ts`（`T_init=None`），代码能跑通，但只有在线初始化通过 `T_init_valid` 与可观测性门控后才输出可信 `T_final`；否则应视为回退。
- **当前数据**：`point_ts_available=false`，时间 offset 退化为固定值，初始化器因激励不足返回 `insufficient_*`，周期校正返回 `lio_failed`，所以“能跑通”不等于“独立标定成功”。

`train.log` 每个 epoch 输出一条 `epoch summary` JSON，`fallback_counts` 汇总该 epoch 内实际回退码，`fallback_reasons` 保留每个回退码首次出现的原因。可视化 `metrics.json` 与 `11_runtime_diagnostics.png` 也会保存 before/after 的 `T_source`、`can_output`、初始化/校正状态和回退列表。

可视化命令（sample_dirs + IMU）：

```bash
cd /media/yflzh/sdb00/Semi-Supervised-Project
PY=/home/yflzh/miniconda3/envs/yolo26deep/bin/python
$PY yololite/visualize_calib.py \
  --data-dir /media/yflzh/sdb00/Semi-Supervised-Project/yololite/train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed \
  --init yololite/runs/calib/viz_yaml/weights/init.pt \
  --trained yololite/runs/calib/viz_yaml/weights/last.pt \
  --out yololite/runs/calib/viz_yaml/vis \
  --model-config cfg/rc_autocalib_train.yaml \
  --layout sample_dirs --sample 1795684153800 \
  --display-points 0 --pcd-dir train/xhf003_202611261709_m/output/lidar/lidar_fairy_top
```

`--display-points 0` 表示显示原始 PCD 全量点（本批 84713 点），与旧版 `lidar2camera_projection_0.png` 的密集效果一致；模型输入仍是 4096 点。

## 6. 当前边界

- PCD 无逐点时间戳：去畸变走 `frame`/fallback。
- 无真实 FAST-LIO/LIO-SAM、Ceres/g2o：初始化/校正使用轻量退化实现，未验证精度。
- 无厂外相机-IMU/雷达-IMU 外参：`init_status` 不会声明 `factory_prior` 成功。
- 无视觉/LiDAR 旋转序列：时间 offset 仍为固定值。
- 单序列 80 样本只用于数据通路验证，不代表泛化标定能力。
