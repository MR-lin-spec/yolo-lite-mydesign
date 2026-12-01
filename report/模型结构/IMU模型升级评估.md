# 模块升级改进思路（整合版）

> **目标**：在保留 RC-AutoCalib 现有 5 个顶层模块（`DataTransform` / `FeatureExtractor` / `FeatureMatching` / `SelectiveFusion` / `RegressionHead`）与 YAML 层图执行器的基础上，把“单帧 + 首帧可靠 + LSTM 递推跟踪”升级为**实车运行时只输入 IMU + LiDAR + Camera，从零在线输出外参/外参变动量**的三段式架构：
> **在线初始化（多帧绝对外参）→ 在线跟踪（单帧 + IMU 慢变修正）→ 周期全局校正（LIO + BA 防漂移）**。
> 配置层面采用**分层 YAML**：`layers` 只描述跟踪阶段拓扑；前置模块、初始化器、全局校正器用独立配置段声明实例、开关与超参，由容器按状态机装配和调用，全部超参在 YAML 中可见、可覆盖、可做 profile 切换。

---

## 一、升级目标与约束

### 1.1 目标

- 实车部署时**不知道当前外参**，只给数据流：`Image_t`、`Radar_PC_t`、`LiDAR_PC_t`、`IMU_Seq`、各自时间戳。
- 在线输出：**绝对外参 \(T_C^L\)** 与**相对初始化值的变动量 \(\Delta T^t = T_{\text{pred}}^t (T_{\text{init}}^0)^{-1}\)**。
- 初始化未完成或置信度低时**不输出外参**，给出可观测性提示。
- 所有模块开关与超参集中在 YAML，训练/部署通过 profile 一键切换。

### 1.2 约束（可观测性决定，不是网络结构能绕过的）

1. **单帧 LiDAR-Camera 外参不可观**：无标定物、无初值时，单帧不可解。
2. **IMU 不观测相机-雷达相对外参**：IMU 测车体运动；刚性固连时车体运动不改变相对外参。
3. **在线初始化必须多帧 + 运动激励 + 跨模态关联 + IMU 运动学桥梁**。
4. **纯递推必漂**：必须配周期全局校正与首帧播种。

因此升级不是“把 `T_init` 换一个来源”，而是**补上两个缺失阶段**（在线初始化、周期全局校正），并把 IMU 放到正确位置：去畸变、运动先验、触发判据。

---

## 二、架构总览

```
                  ┌─────────────────────────────────────────────┐
                  │            SlidingWindowBuffer              │
                  │   image/radar/lidar/imu/ts 多帧缓存与关键帧 │
                  └───────────────┬─────────────────────────────┘
                                  │
        ┌─────────────────────────┼─────────────────────────┐
        │                         │                         │
        ▼                         ▼                         ▼
┌───────────────┐        ┌─────────────────┐        ┌────────────────┐
│ 阶段一 初始化 │        │ 阶段二 跟踪     │        │ 阶段三 全局校正│
│ MultiFrame    │  T_init│ RCAutoCalib     │ T_pred │ GlobalRefiner  │
│ Initializer   ├───────►│ (现有5模块+IMU) ├───────►│ (LIO+BA)       │
│ (LIO+手眼/BA) │        │ 单帧+时序+IMU   │        │ 周期触发       │
└───────┬───────┘        └────────┬────────┘        └───────┬────────┘
        │                         │                         │
        │                         ▼                         │
        │                ┌─────────────────┐                │
        │                │ TemporalState   │◄───────────────┘
        │                │ Manager 状态机  │
        │                └────────┬────────┘
        │                         │
        ▼                         ▼
┌───────────────────────────────────────────────┐
│ ObservabilityAssessor  可观测性/置信度/失败回退 │
└───────────────────────────────────────────────┘

共享前置：IMUPreintegrator、TimeSyncAligner、MotionCompensator
```

**关键状态机**（由 `TemporalStateManager` 维护）：

```
UNINITIALIZED ──运动激励充分且初始化收敛──► TRACKING
      ▲                                        │
      │                          漂移超阈值/匹配失效
      └──────────── NEED_REINIT ◄──────────────┘
```

---

## 三、新增模块清单

| # | 模块 | 类型 | 可学习参数 | 作用 | 触发阶段 |
|---|---|---|---|---|---|
| N1 | `IMUPreintegrator` | 算法模块 | 否（零偏可在线估） | IMU 预积分出 dR/dp/dv，供去畸变、运动先验、时间偏移、BA 因子 | 全程 |
| N2 | `TimeSyncAligner` | 算法模块 | 否 | 时间戳解析/对齐、固定 offset 估计、IMU 插值窗口 | 全程 |
| N3 | `MotionCompensator` | 算法模块 | 否 | 点云去畸变，把每点补偿到相机曝光时刻 | 跟踪/初始化 |
| N4 | `ObservabilityAssessor` | 算法模块 | 否 | 运动激励、匹配内点率、优化协方差、收敛判据 | 全程 |
| N5 | `MultiFrameInitializer` | 优化+匹配 | 内部匹配器可学习 | 多帧 LIO + 跨模态关联 + 手眼/BA 求绝对外参 | 初始化 |
| N6 | `TemporalStateManager` | 状态管理 | 否 | 状态机、LSTM hidden 跨帧、外参递推、重初始化 | 全程 |
| N7 | `GlobalRefiner` | 优化+匹配 | 内部匹配器可学习 | 周期 LIO + BA 绝对校正，抑制递推漂移 | 周期 |
| N8 | `SlidingWindowBuffer` | 数据层 | 否 | 多帧缓存、关键帧抽样、IMU 窗口提取 | 全程 |

**现有模块升级**（不新增类，改接口）：

- `DataTransform`：接收去畸变点云与 `point_ts`，可选 `T_imu_radar` 覆盖。
- `FeatureMatching`：可选 `temporal=True` 增加跨帧匹配监督。
- `RegressionHead`：增加 `imu_prior` 输入与门控融合。
- `CalibrationLoss`：增加 `L_smooth`、`L_init`、`L_obs`、`L_deskew`。
- `RCAutoCalib` 容器：增加状态机调度、初始化/校正子图条件执行、分层 YAML 装配。

---

## 四、新增模块详细设计

### N1. `IMUPreintegrator`

**作用**：在任意两时刻之间对 IMU 做中值积分，输出相对旋转 `dR`、相对平移 `dp`、相对速度 `dv`，并支持静止段零偏估计。它是点云去畸变、帧间运动先验、时间偏移估计、BA 因子的共同底座。

```python
class IMUPreintegrator(nn.Module):
    def __init__(
        self,
        gravity: float = 9.81,
        gravity_axis: int = 1,              # FLU 系 y 轴向上
        gyro_noise: float = 1e-3,
        acc_noise: float = 1e-2,
        bias_estimation: bool = True,       # 静止段估零偏
        static_window: int = 100,           # 静止检测窗口
        static_gyro_thresh: float = 0.02,   # rad/s
        static_acc_thresh: float = 0.1,     # m/s^2
        use_midpoint: bool = True,
        max_preint_sec: float = 0.5,        # 单次预积分最大时长
    ):
        ...

    def forward(
        self,
        imu_seq: Tensor,                    # (B, T_imu, 6)  [wx,wy,wz,ax,ay,az]
        imu_ts: Tensor,                     # (B, T_imu)
        t_start: Tensor,                    # (B,) 或 (B,K)
        t_end: Tensor,                      # (B,) 或 (B,K)
        bias: Optional[Dict[str, Tensor]] = None,  # {'bg':(B,3),'ba':(B,3)}
        estimate_bias: bool = False,
    ) -> Dict[str, Tensor]:
        """
        返回:
            dR:        (B,3,3) 或 (B,K,3,3)
            dp:        (B,3)   或 (B,K,3)
            dv:        (B,3)
            dt:        (B,)
            bg, ba:    (B,3)  零偏（estimate_bias=True 时更新）
            valid:     (B,)   积分窗口是否完整覆盖
            static:    (B,)   窗口内是否静止（供零偏估计/降权）
        """
```

**接口要点**：`bias` 不传时用 `__init__` 初值；`estimate_bias=True` 仅在检测到静止段时更新，否则返回原值。`valid=False` 时下游必须跳过该帧或降权。

---

### N2. `TimeSyncAligner`

**作用**：把相机、雷达、IMU 时间戳统一到同一时钟基准，估计固定 offset，并为每个相机/雷达时刻找 IMU 插值窗口。文件名时间戳解析放在数据层，本模块只处理“已解析的数值时间戳”。

```python
class TimeSyncAligner(nn.Module):
    def __init__(
        self,
        imu_rate: float = 200.0,
        cam_rate: float = 30.0,
        lidar_rate: float = 10.0,
        max_offset: float = 0.1,            # s，最大允许 offset
        clock_offset_init: float = 0.0,     # 相机-IMU 固定时钟偏差初值
        estimate_offset: bool = True,       # 用旋转轨迹相关估 offset
        offset_search_step: float = 1e-3,
        interp_method: str = 'linear',      # 'linear' | 'slerp'
        rot_corr_min: float = 0.6,          # 旋转相关最低阈值
    ):
        ...

    def forward(
        self,
        cam_ts: Tensor,                     # (B, T_cam)
        lidar_ts: Optional[Tensor],         # (B, T_lidar)
        imu_ts: Tensor,                     # (B, T_imu)
        imu_seq: Tensor,                    # (B, T_imu, 6)
        rot_seq_cam: Optional[Tensor] = None,    # (B,T_cam,3) 视觉旋转
        rot_seq_lidar: Optional[Tensor] = None,  # (B,T_lidar,3) LiDAR 旋转
    ) -> Dict[str, Tensor]:
        """
        返回:
            cam_ts_aligned:   (B,T_cam)
            lidar_ts_aligned: (B,T_lidar)
            imu_win_idx:      (B,T_cam,2)  每个相机时刻前后 IMU 索引
            offset_cam_imu:   (B,)
            offset_lidar_imu: (B,)
            sync_valid:       (B,) bool
            rot_corr:         (B,) 旋转相关分数（供 ObservabilityAssessor 用）
        """
```

**接口要点**：`estimate_offset` 依赖旋转序列；若没有 `rot_seq_*`，退化为使用 `clock_offset_init` 固定值，`sync_valid` 只检查时间戳单调与覆盖。

---

### N3. `MotionCompensator`

**作用**：用 IMU 预积分把雷达扫描期间每个点补偿到参考时刻（相机曝光或扫描结束），消除运动畸变。这是跨模态投影对齐干净的前提。

```python
class MotionCompensator(nn.Module):
    def __init__(
        self,
        T_imu_radar: Tensor,                # (4,4) 出厂标定 IMU→Radar，可 buffer
        sweep_duration: float = 0.1,        # s
        mode: str = 'per_point',            # 'per_point'|'per_ring'|'frame'
        use_constant_velocity_fallback: bool = True,
        max_compensation_sec: float = 0.2,
    ):
        ...

    def forward(
        self,
        radar_pc: Tensor,                   # (B,N,>=3)
        point_ts: Tensor,                   # (B,N) 每点相对扫描起始时间
        imu_seq: Tensor,                    # (B,T_imu,6)
        imu_ts: Tensor,                     # (B,T_imu)
        t_ref: Tensor,                      # (B,) 参考时刻（相机曝光）
        T_imu_radar: Optional[Tensor] = None,  # (B,4,4) 可覆盖 init 值
        dR_frame: Optional[Tensor] = None,  # (B,3,3) 帧间旋转，fallback 用
        dp_frame: Optional[Tensor] = None,  # (B,3)
    ) -> Dict[str, Tensor]:
        """
        返回:
            radar_pc_deskewed: (B,N,3)
            deskew_valid:      (B,N) bool
            dR_ref:            (B,3,3) 参考时刻相对扫描起始旋转
            used_fallback:     (B,) bool
        """
```

**接口要点**：`mode='per_point'` 用 `point_ts` 逐点插值；`'per_ring'` 按线束分组；`'frame'` 只做帧级补偿。`point_ts` 缺失且 `use_constant_velocity_fallback=True` 时用 `dR_frame/dp_frame` 线性近似，`used_fallback` 置 True，供 `ObservabilityAssessor` 降权。

---

### N4. `ObservabilityAssessor`

**作用**：判断当前窗口/帧是否满足输出外参的条件。它是“不知道外参”场景下的安全阀：不满足就**不输出**。

```python
class ObservabilityAssessor(nn.Module):
    def __init__(
        self,
        min_rot_excitation: float = 0.2,    # rad，窗口累计旋转
        min_trans_excitation: float = 0.5,  # m
        min_match_inlier_ratio: float = 0.3,
        max_cond_number: float = 1e4,
        min_keyframes: int = 5,
        min_sync_valid: bool = True,
        score_weights: Optional[Dict[str, float]] = None,
    ):
        ...

    def forward(
        self,
        dR_seq: Tensor,                     # (B,K,3,3) IMU 帧间旋转
        dp_seq: Tensor,                     # (B,K,3)
        match_outs: Optional[Dict] = None,  # FeatureMatching 输出
        info_matrix: Optional[Tensor] = None,  # (B,6,6) 优化信息矩阵
        T_steps: Optional[Tensor] = None,   # (B,N,4,4)
        sync_out: Optional[Dict] = None,    # TimeSyncAligner 输出
        deskew_out: Optional[Dict] = None,  # MotionCompensator 输出
    ) -> Dict[str, Tensor]:
        """
        返回:
            excited:          (B,) bool 运动激励充分
            rot_excitation:   (B,)
            trans_excitation: (B,)
            match_inlier:     (B,)
            observability:    (B,) [0,1] 综合分
            converged:        (B,) 迭代外参收敛
            sync_ok:          (B,)
            deskew_ok:        (B,)
            can_output:       (B,) bool 最终判据
            failure_reason:   List[str] 每个 batch 的原因
        """
```

**接口要点**：`can_output = excited & match_inlier_ok & converged & sync_ok & deskew_ok`。任一为 False，容器不输出外参，状态机保持 `UNINIT` 或 `NEED_REINIT`。

---

### N5. `MultiFrameInitializer`（在线初始化，核心新增）

**作用**：多帧滑动窗口内，用 LiDAR-IMU 紧耦合里程计（LIO）得车体轨迹，跨模态关联，手眼标定/BA 求相机-雷达绝对外参，给跟踪器播种。**这是“不知道外参”时从零求解的模块。**

```python
class MultiFrameInitializer(nn.Module):
    def __init__(
        self,
        window_size: int = 10,              # 关键帧数
        min_window: int = 5,
        lio_backend: Optional[nn.Module] = None,   # FAST-LIO/LIO-SAM 类接口
        cross_modal_matcher: Optional[nn.Module] = None,  # 复用 FeatureMatching
        ba_solver_cfg: Optional[Dict] = None,      # Ceres/g2o 参数
        max_iter: int = 50,
        min_obs_score: float = 0.5,
        use_hand_eye: bool = True,
        use_bundle_adjustment: bool = True,
        use_ba_refine_time_offset: bool = True,
        T_cam_imu_init: Optional[Tensor] = None,   # 场景 A 退化用
        T_radar_imu_init: Optional[Tensor] = None,
        frozen_imu_extrinsic: bool = True,         # 出厂 IMU 外参是否冻结
        residual_rot_thresh: float = 0.02,         # rad，收敛阈值
        residual_trans_thresh: float = 0.05,       # m
    ):
        ...

    def forward(
        self,
        image_window: Tensor,               # (B,K,3,H,W)
        radar_pc_window: Tensor,            # (B,K,N_r,3) 已去畸变
        imu_seq: Tensor,                    # (B,T_imu,6)
        imu_ts: Tensor,                     # (B,T_imu)
        cam_ts: Tensor,                     # (B,K)
        dR_seq: Tensor,                     # (B,K-1,3,3)
        dp_seq: Tensor,                     # (B,K-1,3)
        obs_out: Dict,                      # ObservabilityAssessor 输出
        lidar_pc_window: Optional[Tensor] = None,  # (B,K,N_l,3)
        lidar_ts: Optional[Tensor] = None,
        T_cam_imu_factory: Optional[Tensor] = None,
        T_radar_imu_factory: Optional[Tensor] = None,
    ) -> Dict[str, Any]:
        """
        返回:
            T_init:        (B,4,4)  相机-雷达绝对外参初值
            T_init_valid:  (B,) bool
            T_cam_imu:     (B,4,4) 可选
            T_radar_imu:   (B,4,4) 可选
            traj_body:     (B,K,4,4) LIO 车体轨迹
            quality:       dict  {reproj_res, point_plane_res, inlier_ratio, cond_number}
            time_offset:   (B,) 精化后时间偏移
            init_status:   str  'success' | 'insufficient_excitation'
                                 | 'low_match' | 'ba_failed' | 'lio_failed'
        """
```

**接口要点**：

- `lio_backend` 必须提供 `forward(radar_pc_seq, imu_seq, imu_ts) -> {traj_body, deskewed_seq}`；未注入时退化为“IMU 预积分 + 雷达帧间 ICP”轻量实现，精度下降但可跑通。
- `cross_modal_matcher='reuse'` 时把跟踪阶段 `FeatureMatching` 实例传入。
- `T_init = inv(T_cam_imu) @ T_radar_imu`；若 `frozen_imu_extrinsic=False`，BA 同时优化 `T_cam_imu`、`T_radar_imu`。
- **场景 A 退化**：无 LiDAR 或 LIO 失败时，若提供出厂 `T_cam_imu`/`T_radar_imu`，直接链式得 `T_init`，`init_status='success'` 但 `quality` 标记为 `factory_prior`，供下游降权。
- **时间偏移**：`use_ba_refine_time_offset=True` 时，`time_offset` 作为 BA 状态量一起优化。

---

### N6. `TemporalStateManager`

**作用**：状态机与跨帧状态管理。维护 LSTM hidden、上一帧外参、初始化标志、运动激励累计；执行正确的递推 `T_init^t = T_pred^{t-1}`（**不乘车体运动**）；判定重初始化。

```python
class TemporalStateManager(nn.Module):
    STATE_UNINIT = 0
    STATE_INITIALIZING = 1
    STATE_TRACKING = 2
    STATE_NEED_REINIT = 3

    def __init__(
        self,
        hidden_dim: int = 256,
        N_iter: int = 3,
        init_frames_required: int = 5,
        reinit_drift_rot: float = 0.05,     # rad
        reinit_drift_trans: float = 0.1,    # m
        reinit_match_thresh: float = 0.2,
        reinit_consecutive_frames: int = 5,
        smooth_lambda: float = 0.1,
        max_tracking_frames: int = 10000,
        transitions: Optional[Dict] = None, # 从 YAML 注入
    ):
        ...

    def forward(
        self,
        mode: str,                          # 'auto'|'init'|'track'|'reinit'
        T_init_new: Optional[Tensor] = None,    # (B,4,4) 初始化器输出
        T_pred_prev: Optional[Tensor] = None,   # (B,4,4) 上一帧跟踪结果
        hidden_prev: Optional[Tuple] = None,    # LSTM (h,c)
        dT_imu: Optional[Tensor] = None,        # (B,4,4) 帧间车体运动
        obs_out: Optional[Dict] = None,
        frame_idx: int = 0,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """
        返回:
            T_init_current: (B,4,4) 当前帧递给 DataTransform 的初始外参
            hidden:         Tuple 当前 LSTM 状态
            state:          (B,) int 状态码
            should_output:  (B,) bool 是否输出外参
            should_reinit:  (B,) bool 是否触发重初始化
            smooth_weight:  (B,) 自适应平滑权重
            drift_est:      (B,) 相对初始化值的漂移估计
        """
```

**接口要点**：

- **递推物理正确**：`T_init_current = T_pred_prev`；`dT_imu` 只用于 `smooth_weight` 计算和 LSTM 先验，**不乘入外参**。
- **状态转移**：`UNINIT` 收到 `T_init_valid` → `TRACKING`；`TRACKING` 中 `drift_est > 阈值` 或 `obs_out['can_output']=False` 连续 N 帧 → `NEED_REINIT`；`reset=True` 清空 hidden 与状态。
- `smooth_weight` 由 `dT_imu` 大小与 `obs_out['observability']` 共同决定，供 `L_smooth` 加权。
- `transitions` 从 YAML 注入，允许覆盖默认转移条件。

---

### N7. `GlobalRefiner`

**作用**：周期全局校正。关键帧/停车/回环/固定里程触发，用 LIO + BA 做绝对校正，把递推链钉回真值附近。**没有它，长期跟踪必漂。**

```python
class GlobalRefiner(nn.Module):
    def __init__(
        self,
        trigger_distance: float = 200.0,    # m
        trigger_time: float = 60.0,         # s
        trigger_on_stop: bool = True,
        trigger_on_loop: bool = True,
        stop_velocity_thresh: float = 0.01,
        loop_min_distance: float = 5.0,
        min_interval_s: float = 30.0,       # 两次校正最小间隔
        lio_backend: Optional[nn.Module] = None,
        ba_solver_cfg: Optional[Dict] = None,
        max_drift_rot: float = 0.05,
        max_drift_trans: float = 0.1,
        window_size: int = 10,
        min_window: int = 5,
        accept_rot_thresh: float = 0.02,
        accept_trans_thresh: float = 0.05,
    ):
        ...

    def forward(
        self,
        T_pred: Tensor,                     # (B,4,4) 当前跟踪外参
        image_window: Tensor,               # (B,K,3,H,W)
        radar_window: Tensor,               # (B,K,N_r,3) 已去畸变
        imu_window: Tensor,                 # (B,T_imu,6)
        imu_ts_window: Tensor,
        cam_ts_window: Tensor,
        trigger: Dict[str, Any],            # {'distance','time','stop','loop'}
        lidar_window: Optional[Tensor] = None,
        lidar_ts_window: Optional[Tensor] = None,
        obs_out: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        返回:
            T_refined:       (B,4,4)
            corrected:       (B,) bool 是否触发并接受校正
            drift_rot:       (B,)
            drift_trans:     (B,)
            refiner_quality: dict  {reproj_res, point_plane_res, inlier_ratio}
            refiner_status:  str 'not_triggered'|'success'|'rejected'|'lio_failed'
        """
```

**接口要点**：`trigger` 由容器根据 `SlidingWindowBuffer` 累计里程/时间/停车检测/回环检测生成。校正结果只有残差低于 `accept_*_thresh` 才接受，否则 `refiner_status='rejected'`，保持 `T_pred` 不变。

---

### N8. `SlidingWindowBuffer`（数据层，非 `nn.Module`）

**作用**：多帧缓存与关键帧抽样。初始化和全局校正都需要“多帧窗口”，这个模块负责把数据流组织成窗口。

```python
class SlidingWindowBuffer:
    def __init__(
        self,
        max_frames: int = 20,
        keyframe_stride: int = 1,
        imu_window_sec: float = 0.1,
        keyframe_rot_thresh: float = 0.05,
        keyframe_trans_thresh: float = 0.3,
    ):
        ...

    def push(self, frame: Dict[str, Any]) -> None:
        """frame: {image, radar_pc, lidar_pc?, point_ts?, imu_seq, imu_ts,
                   cam_ts, lidar_ts?, frame_idx}"""

    def get_window(self, K=10, mode='latest', t_start=None, t_end=None) -> Dict:
        """返回窗口字典，字段与 push 对应，带 batch 维"""

    def get_imu_window(self, t_start: float, t_end: float) -> Dict[str, Tensor]: ...
    def accumulated_distance(self) -> float: ...
    def is_stopped(self, thresh: float = 0.01) -> bool: ...
    def clear(self) -> None: ...
```

---

## 五、现有模块升级（接口变更）

### 5.1 `DataTransform`

```python
class DataTransform(nn.Module):
    def __init__(
        self,
        img_size, bev_size, cam_K, bev_K_prime=None,
        bev_resolution=0.4, bev_origin=(0,0),
        depth_encoder=None, depth_metric=None,
        ground_offset=0.0, pseudo_stride=4,
        matcher_3d=None, fv_max_tokens=0, bev_max_tokens=0,
        # 新增
        deskew: bool = True,
        T_imu_radar: Optional[Tensor] = None,
        use_deskewed_pc: bool = True,
    ):
        ...

    def forward(
        self,
        image, radar_pc, T,
        lidar_pc=None,
        point_ts: Optional[Tensor] = None,
        radar_pc_deskewed: Optional[Tensor] = None,  # 优先使用
        T_imu_radar: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        新增返回键:
            radar_pc_used:    (B,N,3) 实际使用的点云
            deskew_applied:   (B,) bool
        """
```

### 5.2 `FeatureMatching`（可选跨帧）

```python
class FeatureMatching(nn.Module):
    def __init__(
        self,
        C, d_k=64, mlp_hidden=256, max_tokens=0, d_desc=128,
        matcher_3d=None, use_3d_matcher=False,
        temporal: bool = False,
        temporal_window: int = 1,
        cross_frame_attn: bool = True,
        cross_frame_weight: float = 0.2,
    ):
        ...

    def forward(
        self, F_r, F_i, gt_match=None,
        F_r_seq: Optional[Tensor] = None,
        F_i_seq: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        新增返回键（temporal=True 时）:
            cross_frame_P:       (B,T,m,m)
            temporal_consistency: (B,)
        """
```

### 5.3 `RegressionHead`（IMU 先验 + 门控）

```python
class RegressionHead(nn.Module):
    def __init__(
        self,
        C=256, hidden=256, N=3, rot_scale=0.1,
        lstm=None, rot_head=None, trans_head=None,
        use_imu_prior: bool = True,
        imu_prior_dim: int = 6,
        imu_prior_fuse: str = 'gate',       # 'concat'|'add'|'gate'
        obs_gate: bool = True,
    ):
        ...

    def forward(
        self,
        F_select: Tensor,                   # (B,C)
        hidden=None,
        imu_prior: Optional[Tensor] = None, # (B,6)
        obs_score: Optional[Tensor] = None, # (B,)
    ) -> Dict[str, Tensor]:
        """
        新增返回键:
            gate_value: (B,6) 门控值（imu_prior_fuse='gate'）
            T_inc_raw:  (B,4,4) 未门控增量（供诊断/损失）
        """
```

**作用**：`imu_prior` 帮网络判断“投影错位是外参真的漂了，还是只是车在动”；`obs_gate` 在可观测性低时抑制增量幅度。

### 5.4 `CalibrationLoss`

```python
class CalibrationLoss(nn.Module):
    def __init__(
        self,
        beta: float = 0.1,
        lam: float = 0.75,
        lambda_smooth: float = 0.1,
        lambda_init: float = 0.5,
        lambda_obs: float = 0.05,
        lambda_deskew: float = 0.1,
        smooth_use_adaptive_weight: bool = True,
    ):
        ...

    def forward(
        self,
        T_pred, T_gt,
        match_outs_list,
        T_steps,
        init_out: Optional[Dict] = None,
        obs_out: Optional[Dict] = None,
        deskew_out: Optional[Dict] = None,
        prev_T_pred: Optional[Tensor] = None,
        smooth_weight: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        L_total = L_calib + beta*L_matching
                + lambda_smooth * L_smooth(prev_T_pred, T_pred, smooth_weight)
                + lambda_init   * L_init_consistency(init_out.quality)
                + lambda_obs    * L_obs(obs_out, can_output)
                + lambda_deskew * L_deskew(deskew_out)
        返回 dict: {'loss','loss_calib','loss_matching','loss_smooth',
                    'loss_init','loss_obs','loss_deskew'}
        """
```

---

## 六、容器 `RCAutoCalib` 改造

```python
class RCAutoCalib(nn.Module):
    def __init__(
        self,
        data_transform, feature_extract, fm_fv, fm_bev,
        selective_fusion, regression_head,
        imu_preintegrator: Optional[nn.Module] = None,
        time_sync_aligner: Optional[nn.Module] = None,
        motion_compensator: Optional[nn.Module] = None,
        observability_assessor: Optional[nn.Module] = None,
        online_initializer: Optional[nn.Module] = None,
        temporal_state_manager: Optional[nn.Module] = None,
        global_refiner: Optional[nn.Module] = None,
        window_buffer: Optional[Any] = None,
        N: int = 3, beta: float = 0.1, lam: float = 0.75,
        lambda_smooth: float = 0.1, lambda_init: float = 0.5,
        init_mode: str = 'online',
        T_init_manual: Optional[Tensor] = None,
        enable_global_refiner: bool = True,
        enable_preprocess: bool = True,
        strict_output: bool = True,
    ):
        ...

    def forward(
        self,
        image, radar_pc, imu_seq, imu_ts, cam_ts,
        point_ts: Optional[Tensor] = None,
        lidar_ts: Optional[Tensor] = None,
        T_init: Optional[Tensor] = None,
        lidar_pc: Optional[Tensor] = None,
        gt_T: Optional[Tensor] = None,
        mode: str = 'auto',
        frame_idx: int = 0,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """
        返回:
            T_final:      (B,4,4) 或 None（不可输出时）
            T_steps:      (B,N,4,4)
            delta_T:      (B,4,4) 相对初始化值的变动量
            state:        (B,) int
            can_output:   (B,) bool
            init_out/obs_out/sync_out/deskew_out/refiner_out: dict | None
            loss / loss_dict: 训练且给 gt_T 时返回
        """
```

**执行逻辑**：

1. `reset=True` → 清空 `SlidingWindowBuffer`、`TemporalStateManager`。
2. 前置：`TimeSyncAligner` → `IMUPreintegrator` → `MotionCompensator`。
3. `state == UNINIT` 且窗口够 → `MultiFrameInitializer` → `T_init_valid` → 状态转 `TRACKING`。
4. `state == TRACKING` → 现有 5 模块跟踪（`T_init_current` 来自 `TemporalStateManager`，`imu_prior` 来自 `IMUPreintegrator`）。
5. 每帧后 `ObservabilityAssessor` 判定 `can_output`；False 连续 N 帧 → `NEED_REINIT`。
6. 触发条件满足且 `enable_global_refiner` → `GlobalRefiner` → 接受则更新 `T_pred` 并重置漂移累计。
7. 训练且 `gt_T` → 计算 `CalibrationLoss`。

---

## 七、YAML 配置方案

### 7.1 设计原则：层图管拓扑，配置段管实例与超参

现有 `layers` 只适合表达**无状态、每帧必走、按序串联**的模块。前置模块、初始化器、全局校正器有三个特点，不适合塞进层图：

1. **有内部状态**：`IMUPreintegrator` 维护零偏，`TimeSyncAligner` 维护 offset。
2. **条件调用**：初始化只在 `UNINIT` 调用；全局校正只在触发条件满足时调用。
3. **多帧输入**：初始化器和校正器吃的是窗口（`B,K,...`），不是单帧 `B,...`。

因此采用 **“分层 YAML”**：`layers` 只描述跟踪阶段拓扑，其余模块用独立配置段声明实例、开关和超参，由容器按状态机装配和调用。

### 7.2 YAML 分段总览

| 段 | 作用 | 是否必需 | 对应模块 |
|---|---|---|---|
| `model` | 容器级控制：迭代数、损失权重、profile | 是 | `RCAutoCalib` |
| `parameters` | 跨模块共享构建参数 | 是 | 所有模块共享 |
| `preprocess` | 前置模块：时间对齐、IMU 预积分、去畸变 | 否（缺省启用） | N1~N3 |
| `perception` | 可观测性评估 + 滑动窗口缓冲 | 否 | N4、N8 |
| `initializer` | 在线初始化器 | `init_mode=online` 时必需 | N5 |
| `state_machine` | 状态机阈值与转移条件 | 否 | N6 |
| `refiner` | 全局校正器与触发条件 | `enable_global_refiner=true` 时必需 | N7 |
| `loss` | 各损失项权重 | 否 | `CalibrationLoss` |
| `layers` | **仅跟踪阶段**层图 | 是 | 现有 5 模块 |

每个非层图模块统一用四元组声明，与 `layers` 语义对齐：

```yaml
<段名>:
  <角色名>:
    enabled: true          # false 时容器跳过构建与调用
    type: <类名>           # 可省略，默认按角色名映射
    args: { ... }          # 构造参数，缺省用类默认值
    depends_on: [ ... ]    # 可选，声明依赖，解析时校验
```

### 7.3 完整示例 YAML（实车 full profile）

```yaml
model:
  profile: full            # 'full' | 'tracking_only' | 'debug'
  iterations: 3
  init_mode: online        # 'online' | 'factory' | 'manual'
  enable_preprocess: true
  enable_initializer: true
  enable_global_refiner: true
  enable_observability: true
  strict_output: true      # true: can_output=False 时不输出外参

parameters:
  C: 256
  img_size: [900, 1600]
  bev_size: [200, 200]
  cam_K: [[900.0, 0.0, 800.0], [0.0, 900.0, 450.0], [0.0, 0.0, 1.0]]
  bev_resolution: 0.4
  bev_origin: [0.0, 0.0]
  fv_max_tokens: 1024
  bev_max_tokens: 0
  pretrained_semantic: true
  imu_rate: 200.0
  cam_rate: 30.0
  lidar_rate: 10.0
  T_imu_radar: null        # 出厂标定，null 走场景 B
  T_cam_imu: null

preprocess:
  time_sync_aligner:
    enabled: true
    args: {imu_rate: 200.0, cam_rate: 30.0, lidar_rate: 10.0,
           max_offset: 0.1, clock_offset_init: 0.0, estimate_offset: true,
           interp_method: linear, rot_corr_min: 0.6}
  imu_preintegrator:
    enabled: true
    args: {gravity: 9.81, gravity_axis: 1, bias_estimation: true,
           static_window: 100, static_gyro_thresh: 0.02,
           static_acc_thresh: 0.1, max_preint_sec: 0.5}
  motion_compensator:
    enabled: true
    args: {sweep_duration: 0.1, mode: per_point,
           use_constant_velocity_fallback: true, max_compensation_sec: 0.2}

perception:
  sliding_window_buffer:
    enabled: true
    args: {max_frames: 20, keyframe_stride: 1, imu_window_sec: 0.1,
           keyframe_rot_thresh: 0.05, keyframe_trans_thresh: 0.3}
  observability_assessor:
    enabled: true
    args: {min_rot_excitation: 0.2, min_trans_excitation: 0.5,
           min_match_inlier_ratio: 0.3, max_cond_number: 10000.0,
           min_keyframes: 5, min_sync_valid: true,
           score_weights: {rot: 0.3, trans: 0.2, match: 0.3, cond: 0.2}}

initializer:
  enabled: true
  args:
    window_size: 10
    min_window: 5
    max_iter: 50
    min_obs_score: 0.5
    use_hand_eye: true
    use_bundle_adjustment: true
    use_ba_refine_time_offset: true
    frozen_imu_extrinsic: true
    residual_rot_thresh: 0.02
    residual_trans_thresh: 0.05
    lio_backend: null
    cross_modal_matcher: reuse
    ba_solver: {type: ceres, max_num_iterations: 50,
                function_tolerance: 1.0e-6, gradient_tolerance: 1.0e-10}

state_machine:
  args:
    hidden_dim: 256
    N_iter: 3
    init_frames_required: 5
    reinit_drift_rot: 0.05
    reinit_drift_trans: 0.1
    reinit_match_thresh: 0.2
    reinit_consecutive_frames: 5
    smooth_lambda: 0.1
    max_tracking_frames: 10000
    transitions:
      UNINIT_to_TRACKING: {init_valid: true, obs_score_min: 0.5}
      TRACKING_to_NEED_REINIT:
        any_of:
          - drift_rot_gt: 0.05
          - drift_trans_gt: 0.1
          - match_inlier_lt: 0.2
        consecutive: 5
      NEED_REINIT_to_UNINIT: {clear_buffer: true}

refiner:
  enabled: true
  args:
    window_size: 10
    min_window: 5
    max_drift_rot: 0.05
    max_drift_trans: 0.1
    accept_rot_thresh: 0.02
    accept_trans_thresh: 0.05
    lio_backend: null
    ba_solver: {type: ceres, max_num_iterations: 50}
    triggers:
      distance_m: 200.0
      time_s: 60.0
      on_stop: true
      stop_velocity_thresh: 0.01
      on_loop: true
      loop_min_distance: 5.0
      min_interval_s: 30.0

loss:
  args:
    beta: 0.1
    lam: 0.75
    lambda_smooth: 0.1
    lambda_init: 0.5
    lambda_obs: 0.05
    lambda_deskew: 0.1
    smooth_use_adaptive_weight: true

layers:
  - [[image, radar_pc, state.T, lidar_pc], 1, DataTransform, {}]
  - [-1, 1, FeatureExtractor, {}]
  - [[1.FV_R, 1.FV_I, 0.gt_match_mask_FV], 1, FeatureMatching, {branch: fv}]
  - [[1.BEV_R, 1.BEV_I, 0.gt_match_mask_BEV], 1, FeatureMatching, {branch: bev}]
  - [[3.F_match, 2.F_match], 1, SelectiveFusion, {}]
  - [[-1, 1.imu_prior, 1.obs_score], 1, RegressionHead, {use_imu_prior: true}]
```

### 7.4 解析与装配流程

`build_rc_autocalib_model(cfg)` 读取 YAML 后按固定顺序装配：

1. **合并与覆盖**：`default_yaml → profile 覆盖 → runtime dict 覆盖`。runtime dict 只覆盖同名键，不改变结构。
2. **构造 `parameters` 共享对象**：`cam_K`、`bev_K_prime`、尺寸、频率；这些对象被多个模块引用，只构造一次。
3. **构造前置模块**：按 `preprocess.*.enabled` 逐个构造，`args` 与共享参数合并；`T_imu_radar: null` 时从 `parameters.T_imu_radar` 取。
4. **构造感知模块**：`SlidingWindowBuffer`、`ObservabilityAssessor`。
5. **构造初始化器**：`enabled && init_mode=='online'` 时构造；`cross_modal_matcher: reuse` 时把第 6 步构造好的 `FeatureMatching` 实例传入。
6. **构造层图模块**：按 `layers` 声明实例化 5 模块。
7. **构造状态机与校正器**：`TemporalStateManager`、`GlobalRefiner`。
8. **构造损失**：`CalibrationLoss`。
9. **装配容器**：`RCAutoCalib(...)` 接收所有实例和开关。

**依赖校验**（构建期报错，不静默）：

- `init_mode=='online'` → `initializer.enabled && preprocess.imu_preintegrator.enabled && perception.observability_assessor.enabled`。
- `enable_global_refiner` → `refiner.enabled && perception.sliding_window_buffer.enabled`。
- `preprocess.motion_compensator.enabled` → `imu_preintegrator.enabled`。
- `layers` 引用 `imu_prior`/`obs_score` → 对应模块必须 enabled。
- `initializer.cross_modal_matcher=='reuse'` → `layers` 中必须有 `FeatureMatching`。

### 7.5 Profile 与参数覆盖

**优先级**：`类默认值 < YAML 段 args < YAML profile 覆盖 < runtime dict < 代码显式传参`。

**Profile 快捷开关**：

| profile | preprocess | initializer | refiner | observability | 用途 |
|---|---|---|---|---|---|
| `full` | on | on | on | on | 实车部署 |
| `tracking_only` | on | off | off | on | 已有可靠外参，只跟踪 |
| `debug` | 可关 | 可关 | 可关 | on | 小图跑通形状 |

运行时覆盖示例：

```python
runtime_cfg = {
    "C": 64,
    "img_size": (256, 456),
    "cam_K": [[300.0,0.0,228.0],[0.0,300.0,128.0],[0.0,0.0,1.0]],
    "pretrained_semantic": False,
    "preprocess": {"motion_compensator": {"args": {"mode": "frame"}}},
    "refiner": {"enabled": False},
}
model = build_rc_autocalib_model(runtime_cfg)
```

可准备 `rc_autocalib_train.yaml`（`refiner.enabled=False`、`initializer.use_bundle_adjustment=False`）和 `rc_autocalib_deploy.yaml`（`profile: full`），共用 `layers` 与 `parameters`，只差开关。

---

## 八、状态机与推理数据流

```
帧 t 到达
  │
  ├─ TimeSyncAligner：对齐时间戳，取 IMU 窗口
  ├─ IMUPreintegrator：算帧间 dR/dp，更新零偏（静止时）
  ├─ MotionCompensator：雷达点去畸变
  ├─ ObservabilityAssessor（前置）：sync_ok / deskew_ok
  │
  ├─ state == UNINIT?
  │     ├─ SlidingWindowBuffer 窗口够 且 excited
  │     │     └─ MultiFrameInitializer → T_init_valid?
  │     │            ├─ 是 → TemporalStateManager 转 TRACKING，T_init_current=T_init
  │     │            └─ 否 → 不输出，继续采集
  │     └─ 否则 → 不输出，继续采集
  │
  ├─ state == TRACKING?
  │     ├─ T_init_current = T_pred_prev（不乘车体运动）
  │     ├─ 现有 5 模块 + RegressionHead(imu_prior) 迭代 N 步
  │     ├─ ObservabilityAssessor（后置）→ can_output?
  │     │     ├─ 是 → 输出 T_final / delta_T
  │     │     └─ 否 → 连续 N 帧 → 转 NEED_REINIT
  │     └─ 触发条件满足 → GlobalRefiner → 接受则更新 T_pred
  │
  └─ state == NEED_REINIT?
        └─ 清空窗口/状态，回 UNINIT
```

---

## 九、训练策略

1. **真值来源**：nuScenes 自带唯一外参作 `T_gt`；`T_init` 不再人工加噪，而由 `MultiFrameInitializer` 或 IMU 链推出“带真实物理噪声”的值。
2. **初始化器训练**：用离线 LIO 轨迹 + 真值外参监督 BA 残差；无真值时用自监督几何残差（重投影 + 点面）与一致性检查。
3. **跟踪器训练**：`T_init` 分布覆盖真实支架慢变（IMU 递推 + 小扰动），而非纯随机噪声。
4. **损失**：`L_total = L_calib + β·L_matching + λ_s·L_smooth + λ_i·L_init + λ_o·L_obs + λ_d·L_deskew`。
5. **时序采样**：用 `clip/序列采样` 固定 batch 内时序，维护 hidden；`L_smooth` 用 `smooth_weight` 加权。
6. **消融**：去畸变 on/off、IMU 先验 on/off、跨帧匹配 on/off、全局校正 on/off，分别验证贡献。

---

## 十、工程落地与调参指南

### 10.1 风险与对策

| 风险 | 说明 | 对策 |
|---|---|---|
| 坐标系不一致 | cam RDF vs IMU/Radar FLU/RFU | 固定 `R_cam^imu` 统一，写入 `parameters` |
| 时间不同步 | IMU 200Hz、Cam 30Hz、LiDAR 10Hz | `TimeSyncAligner` + 文件名时间戳解析 + 固定 offset 标定 |
| 时钟源 offset | cam/IMU 不同时钟 | 一次同步事件标定 offset，`clock_offset_init` |
| 零偏漂移 | Bias 累积 | 静止段估 Bias + `IMUPreintegrator` 在线更新 |
| IMU 积分漂移 | 纯积分位置误差放大 | 短时窗预积分 + LiDAR/视觉/网络校正 |
| 外参递推乘车体运动 | 概念错误 | `TemporalStateManager` 强制 `T_init=T_pred_prev`，`dT_imu` 只做先验/去畸变/触发 |
| 场景 B 长期漂移 | 纯递推累积 | `GlobalRefiner` 周期 LIO+BA |
| 单帧→时序改造成本 | 数据加载需保序 | `SlidingWindowBuffer` + 序列采样 + 固定 batch 时序 |
| 缺出厂 IMU 外参 | 场景 A 不可用 | 退化为场景 B 在线估计，`frozen_imu_extrinsic=False` |
| 初始化失败 | 运动激励不足/匹配差 | `ObservabilityAssessor` 不出外参，提示继续采集 |
| 显存 | FV `m×m` 注意力 | 保留 `fv_max_tokens`，跨帧匹配默认关闭 |

### 10.2 调参指南

| 想改善 | 优先调 | 次选 |
|---|---|---|
| 初始化成功率 | `observability_assessor.min_*_excitation`、`initializer.window_size` | `min_match_inlier_ratio` |
| 初始化精度 | `initializer.use_bundle_adjustment`、`use_ba_refine_time_offset`、`ba_solver.max_num_iterations` | `frozen_imu_extrinsic` |
| 跟踪抖动 | `loss.lambda_smooth`、`state_machine.smooth_lambda` | `model.iterations` |
| 长期漂移 | `refiner.triggers.distance_m/time_s`、`accept_*_thresh` | `max_tracking_frames` |
| 误输出外参 | `model.strict_output`、`observability.min_match_inlier_ratio` | `state_machine.reinit_*` |
| 时间不同步误差 | `time_sync_aligner.max_offset/estimate_offset`、`initializer.use_ba_refine_time_offset` | `clock_offset_init` |
| 去畸变效果 | `motion_compensator.mode`、`max_compensation_sec` | `imu_preintegrator.max_preint_sec` |
| 算力 | `refiner.enabled`、`initializer.window_size`、`fv_max_tokens` | `model.iterations` |

**关键参数影响说明**：

- `max_offset` 太大 → 时间对齐可能搜到错误极值；太小 → 真实 offset 超出范围，`sync_valid` 一直 False。建议先离线统计一次再定。
- `min_rot_excitation` / `min_trans_excitation` 是“能否开始初始化”的门槛。城市道路通常 0.2 rad / 0.5 m 够；停车场低速需下调，高速路大弯需上调。
- `window_size` 太小 → 约束不足；太大 → 计算慢且旧帧运动可能不满足“刚性固连”假设。5~10 是关键帧常用值。
- `reinit_*` 决定多快触发重初始化。太敏感 → 频繁重初始化，输出中断；太迟钝 → 漂移后还在输出错误外参。
- `refiner.triggers.distance_m/time_s` 是算力与漂移的折中。城市低速可 100 m / 30 s；高速可 500 m / 120 s。
- `accept_*_thresh` 决定校正结果是否采纳。设太松 → 错误校正被接受；太紧 → 校正永远被拒，等于没开。

---

## 十一、与现有代码的衔接清单

| 现有文件 | 改动 |
|---|---|
| `nn/modules/rc_autocalib_submodules.py` | 新增 N1~N4 算法子模块；`ActionLSTM`/`ParamHead` 增加 `imu_prior` 分支 |
| `nn/modules/rc_autocalib.py` | 新增 N5~N7 顶层模块与 `SlidingWindowBuffer`；`RCAutoCalib` 增加状态机调度与分层 YAML 装配；`CalibrationLoss` 扩展 |
| `nn/modules/rc_autocalib_yaml_parser.py` | 支持 `preprocess`/`perception`/`initializer`/`state_machine`/`refiner`/`loss` 段解析；支持 `imu_prior`、`obs_score` 输入引用；构建期依赖校验 |
| `nn/modules/__init__.py` | 导出新增类 |
| `cfg/rc_autocalib.yaml` | 按 7.3 节扩展 |
| `cfg/rc_autocalib_train.yaml` / `rc_autocalib_deploy.yaml` | 新增两份 profile 配置，共用 `layers`/`parameters` |
| `nn/tasks.py` | `build_rc_autocalib_model` 透传新增参数 |
| `report/模型结构/模块接口说明.md` | 同步更新接口表 |
| `report/模型结构/自标定算法网络结构yaml驱动说明.md` | 更新分层 YAML 语义说明 |

---

## 十二、小结

- **新增 8 个模块**：`IMUPreintegrator`、`TimeSyncAligner`、`MotionCompensator`、`ObservabilityAssessor`、`MultiFrameInitializer`、`TemporalStateManager`、`GlobalRefiner`、`SlidingWindowBuffer`。
- **现有 5 模块保留**，仅做接口扩展：`DataTransform` 接去畸变点云、`FeatureMatching` 可选跨帧、`RegressionHead` 接 IMU 先验、`CalibrationLoss` 增四项、`RCAutoCalib` 增状态机调度。
- **核心物理原则**：外参递推不乘车体运动；IMU 只做去畸变/运动先验/触发；在线初始化必须多帧 + 运动激励 + 跨模态关联；周期全局校正不可省。
- **输出策略**：初始化收敛前**不输出外参**；跟踪期输出 `T_final` 与 `delta_T`；可观测性不足时降权或转重初始化。
- **YAML 分层**：`layers` 管跟踪拓扑；`preprocess`/`perception`/`initializer`/`state_machine`/`refiner`/`loss` 独立段管实例、开关、超参；统一 `enabled / type / args / depends_on` 格式；构建期依赖校验；`profile` 一键切训练/部署；runtime dict 只覆盖字段不改变结构。
- **所有超参可见**：窗口大小、阈值、触发距离、损失权重、BA 求解器参数全部在 YAML，调参不用改 Python。


---

## 附录 A：输入 / 输出张量规格表

本附录把散落在各模块参数注释与 YAML 中的尺寸、单位、坐标系收敛成一张统一规约表，并补上前几节未明确的**坐标系方向约定**、**IMU 原始 JSON → 张量映射**、以及 **`can_output=False` 时 `None` 的下游消费契约**三处约定。

### A.1 记号与变换方向约定（先约定，后一切公式）

为避免 `T_cam_imu`、`T_C^L`、`inv(T_cam_imu)@T_radar_imu` 等写法在左右乘上产生歧义，全文统一如下记号：

- **变换记号**：\(T_{A \rightarrow B}\) 表示"把 \(A\) 系坐标变到 \(B\) 系"，满足 **左乘**：
  \[ p_B = T_{A \rightarrow B} \cdot p_A,\quad p=(x,y,z,1)^{\top} \]
- 报告中简写 \(T^{B}_{A}\)（如上标/下标形式 `T_C^L`）一律等价于 \(T_{A \rightarrow B}\)，即 **\(p_{C} = T^{C}_{L}\, p_{L}\)**（把 LiDAR/雷达系点变到相机系）。
- 所有外参一律用 **4×4 齐次矩阵**：\(T=\begin{bmatrix}R & t\\ 0_{1\times3} & 1\end{bmatrix}\)，\(R\in SO(3)\)，**平移 \(t\) 单位为米 (m)**，旋转以 \(R\) 存储（网络回归头内部用旋转向量/四元数表示，输出时转回 \(R\)）。
- 链式组合按右到左作用：\(T_{A\rightarrow C} = T_{B\rightarrow C}\,T_{A\rightarrow B}\)。

> **对报告 1.1 / N5 链式的勘误说明**：N5 接口要点原写 `T_init = inv(T_cam_imu) @ T_radar_imu`，在上面的统一记号下正确的相机—雷达外参（把雷达点变到相机系）应为
> \[ T^{C}_{R} = T_{\text{imu}\rightarrow C}\;\big(T_{\text{imu}\rightarrow R}\big)^{-1} \]
> 即先由 \( (T_{\text{imu}\rightarrow R})^{-1} \) 把雷达点变到 IMU 系，再由 \(T_{\text{imu}\rightarrow C}\) 变到相机系。落地时以本附录记号为准；原简写视为符号习惯差异，按本式实现即可，不改变算法含义。

### A.2 顶层容器 `RCAutoCalib.forward` 输入张量规格

坐标系列指该张量数据所处的本体坐标系；"坐标系约定"见 A.1。`B` 为 batch，各维度取值见 A.4。

| 字段 | dtype | shape | 单位 / 内容 | 坐标系 | 必需 | 说明 |
|---|---|---|---|---|---|---|
| `image` | float32 | `(B,3,H,W)` | 像素，归一化至 [0,1] 或 ImageNet 均值方差 | 相机成像 | 是 | `H,W = parameters.img_size`（默认 `[900,1600]`），通道 RGB |
| `radar_pc` | float32 | `(B,N,>=3)` | m；列 `x,y,z[,intensity,doppler]` | 雷达本体 | 是 | 第 4/5 列为可选强度/多普勒通道，存在则 `DataTransform` 可用，网络默认只取前 3 列 |
| `imu_seq` | float32 | `(B,T_imu,6)` | `[wx,wy,wz,ax,ay,az]`；gyro rad/s、acc m/s² | IMU 本体（FLU，y 向上） | 是 | 6 通道含义即此顺序，与 N1 对齐 |
| `imu_ts` | float64 | `(B,T_imu)` | s（IMU 单调时钟基准） | — | 是 | 单调递增；来源见 A.3 文件名解析 |
| `cam_ts` | float64 | `(B,T_cam)` | s（相机时钟，需经对齐） | — | 是 | 跟踪阶段一般 `T_cam=1`（当前帧曝光时刻） |
| `point_ts` | float32 | `(B,N)` | s，每点相对本帧扫描起始时刻 | — | 否 | 缺省则 N3 走 `frame` 级 fallback |
| `lidar_ts` | float64 | `(B,T_lidar)` 或 `(B,K)` | s | — | 否 | 在线初始化/全局校正用；跟踪阶段可不给 |
| `lidar_pc` | float32 | `(B,K,N_l,3)` | m；`x,y,z[,intensity]` | LiDAR 本体 | 否 | `K` 为窗口关键帧数；初始化/校正用 |
| `T_init` | float32 | `(B,4,4)` | 齐次外参 \(T^{C}_{R}\) | 雷达→相机 | 否 | `init_mode=manual` 或外部播种时给；`online` 时由初始化器产出，容器忽略入参 |
| `gt_T` | float32 | `(B,4,4)` | 齐次外参 \(T^{C}_{L}\) | LiDAR/雷达→相机 | 否 | 仅训练；同 A.1 方向约定 |
| `mode` | str | 标量 | `auto`/`init`/`track`/`reinit` | — | 否 | 默认 `auto`，由状态机决定 |
| `frame_idx` | int | 标量 | 帧序号 | — | 否 | 供状态机计数/重初始化计时 |
| `reset` | bool | 标量 | — | — | 否 | 清空缓冲与状态机 |

### A.3 IMU 原始 JSON → 张量通道映射

以提供的样例 `{"acc":{"x","y","z"},"gyro":{"x","y","z"},"imu_status":17}` 为例，逐字段落到 `imu_seq` 与门控：

| JSON 字段 | 落到 | 通道/位置 | 换算 | 备注 |
|---|---|---|---|---|
| `gyro.x/y/z` | `imu_seq[:,:,0:3]` | `wx,wy,wz` | 直接，单位 rad/s | 需先减 `bg`（N1 在线估） |
| `acc.x/y/z` | `imu_seq[:,:,3:6]` | `ax,ay,az` | 直接，单位 m/s² | 含重力，重力对齐见 N1；样例 `acc.y≈-9.86` 印证 FLU/ y 向上，与 `gravity_axis=1` 一致 |
| `imu_status` | **不进张量** | 作为样本有效性门控 | — | 仅"有效"状态（如 17）的样本纳入窗口；无效样本置 `IMUPreintegrator.valid=False` 或直接丢弃，不写入 `imu_seq` |
| （无时间戳字段） | `imu_ts` | — | 由文件名解析（A.4） | 样例 JSON 缺 `timestamp`，必须靠文件名补时间戳，否则无法预积分 |

通道顺序固定为 `[wx,wy,wz,ax,ay,az]`；若硬件为 `ax,ay,az,wx,wy,wz` 需在数据加载层重排，**不要在模型内猜顺序**。

### A.4 关键维度取值 / 采样率与窗口对应关系

| 符号 | 含义 | 取值 / 推导 | 来源 |
|---|---|---|---|
| `B` | batch | 训练按显存定；部署常 `B=1` | 训练脚本 |
| `H,W` | 图像高宽 | 默认 `[900,1600]`；debug profile 可 `[256,456]` | `parameters.img_size` |
| `N` | 雷达点数 | 可变长；建议 pad/pool 到固定上限（如 512） | 数据层 |
| `T_imu` | IMU 序列长度 | \(=\) IMU 频率 × 窗口秒；200Hz×0.1s≈20；预积分窗 0.5s≈100 | `imu_rate`、`imu_window_sec`/`max_preint_sec` |
| `K` | 窗口关键帧数 | 5~10（`window_size=10`,`min_window=5`） | `initializer.window_size` |
| `T_cam` | 相机帧数 | 跟踪 1；初始化窗口 = K | 数据层 |
| `N_l` | 单 LiDAR 帧点数 | 原始点数下采样后固定（如 20000） | 数据层 |
| 采样率 | IMU/Cam/LiDAR | 200/30/10 Hz（示例） | `parameters.*_rate` |

文件名时间戳解析（13 位毫秒、16 位微秒归一到 ns，保证单调），与正文 7.2 节代码一致；解析结果分别填入 `cam_ts`/`imu_ts`/`lidar_ts`/`point_ts`。

### A.5 输出张量规格与消费契约

| 字段 | dtype | shape | 坐标系 / 方向 | 说明 |
|---|---|---|---|---|
| `T_final` | float32 | `(B,4,4)` 或 **None** | \(T^{C}_{R}\)：`p_cam = T_final · p_radar` | 跟踪期绝对外参；不可输出时为 None |
| `delta_T` | float32 | `(B,4,4)` | 相对变动量 \(T^{t}_{\text{pred}}(T^{0}_{\text{init}})^{-1}\) | 相对初始化基准的漂移；左乘当前外参可还原绝对值 |
| `T_steps` | float32 | `(B,N_iter,4,4)` | 同 `T_final` | 迭代中间结果，仅诊断 |
| `state` | int64 | `(B,)` | — | 状态机码（0~3） |
| `can_output` | bool | `(B,)` | — | 与 `T_final is not None` 逐样本一致 |
| `loss`/`loss_dict` | float32 | 标量 / dict | — | 训练且给 `gt_T` 时返回 |

**`can_output=False` / `T_final=None` 消费契约（必须遵守）**：

1. 调用方**必须先判 `None`**：`if T_final is None: 沿用上一有效外参 / 触发重初始化`，**严禁**把 `None` 当单位阵或零矩阵参与投影。
2. 逐样本判定：`B>1` 时部分样本可能 `None`，用 `can_output` 做掩码，只对有效样本更新下游标定库。
3. `strict_output=True`（默认）下不可输出即返回 `None`；设为 `False` 仅用于调试可视化，会把最后一次有效 `T_pred` 原样带出，不代表当前帧可信。

---

## 附录 B：核心算法伪代码

本附录补上正文各模块 `forward` 内部"具体怎么算"，覆盖 N1 预积分、N3 去畸变、N5 手眼+BA、N4 可观测性评分、损失各项表达式。均为可直接照写的实现级伪代码，记号遵循 A.1。

### B.1 N1 `IMUPreintegrator` —— 中值积分 + 静止零偏估计

**预积分递推（中值法，相对量）**：对窗口 \([t_k,t]\) 内相邻样本 \(i\rightarrow i{+}1\)，\(\Delta t=t_{i+1}-t_i\)，
去偏角速度 \(\tilde{\omega}_i=\omega_i-b_g\)，去偏去重力加速度 \(\tilde{a}_i = a_i - b_a - g\cdot \hat{e}_{y}\)（FLU，`gravity_axis=1`）：

```python
def preintegrate(imu_seq, imu_ts, bias, gravity=9.81, axis=1):
    bg, ba = bias['bg'], bias['ba']           # (B,3)
    dR = eye(3)                                # (B,3,3)
    dp = zeros(3); dv = zeros(3)               # (B,3)
    e_y = zeros(3); e_y[axis] = gravity        # 重力向量
    for i in range(len(imu_ts)-1):
        dt   = imu_ts[...,i+1] - imu_ts[...,i]              # (B,)
        w    = 0.5*(imu_seq[...,i,0:3]   + imu_seq[...,i+1,0:3]) - bg   # 中值角速度
        a    = 0.5*(imu_seq[...,i,3:6]   + imu_seq[...,i+1,3:6]) - ba   # 中值加速度(机体)
        a0   = einsum('bij,bj->bi', dR, a)                   # R_k^i * a_i(转到起始相对系)
        dR   = dR @ exp_so3(w * dt[:,None])                  # 旋转右乘增量
        dp   = dp + dv*dt[:,None] + 0.5*a0*dt[:,None]**2     # 位置中值更新
        dv   = dv + a0*dt[:,None]
    return dR, dp, dv
```

- `exp_so3`：Rodrigues 公式（旋转向量→\(R\)）。
- 输出即正文 `forward` 的 `dR/dp/dv/dt`；`valid` 由窗口首尾时间戳是否覆盖 `[t_start,t_end]` 判定。

**静止零偏估计（仅静止段更新）**：

```python
def update_bias_static(imu_seq, gyro_thr=0.02, acc_thr=0.1):
    w  = imu_seq[..., -static_window:, 0:3]      # 最近窗口角速度
    a  = imu_seq[..., -static_window:, 3:6]
    gyro_std  = w.std(dim=-2).max(-1).values      # (B,)
    acc_std   = a.std(dim=-2).max(-1).values
    static    = (gyro_std < gyro_thr) & (acc_std < acc_thr)   # (B,) bool
    bg_new = where(static, w.mean(-2), bg_old)    # 静止时角速度均值≈bg
    ba_new = where(static, a.mean(-2) - e_y_hat*gravity, ba_old)  # 静止减重力方向得 ba
    return bg_new, ba_new, static
```

`static=False` 时零偏保持上一值不动（避免把运动激励误当偏置）。

### B.2 N3 `MotionCompensator` —— 逐点去畸变

目标：把扫描期内每个点 \(p_i\)（采集时刻 \(t_i\)）补偿到参考时刻 \(t_{\text{ref}}\)（相机曝光）。链式经 IMU 本体：
\[ p_{C} = T_{\text{imu}\rightarrow C}\;\underbrace{T^{t_i \rightarrow t_{\text{ref}}}_{\text{imu}}}_{\text{预积分}}\;T_{R\rightarrow \text{imu}}\;p^{R}_i \]

```python
def deskew_per_point(radar_pc, point_ts, imu_seq, imu_ts, t_ref, T_imu_radar, T_imu_cam):
    T_r_imu   = inverse(T_imu_radar)                 # (B,4,4) 雷达->IMU
    T_rimu_imu= inverse(T_imu_radar)
    out = zeros(radar_pc.shape[:-1]+ (3,)); valid = ones(B,N)
    for j in range(N):
        # 该点到参考时刻的相对运动（IMU 系）
        T_rel = preintegrate_window(imu_seq, imu_ts, t0=point_ts[:,j], t1=t_ref)  # dR,dp
        T_rel4 = compose(T_rel.dR, T_rel.dp)          # (B,4,4)
        p_imu = T_imu_radar @ pad(radar_pc[:,j,:3])    # 雷达->IMU
        p_imu_ref = T_rel4 @ p_imu                     # IMU 系内补偿到参考时刻
        out[:,j] = unpad(inverse(T_imu_cam) @ p_imu_ref if use_cam else p_imu_ref)
        valid[:,j] = in_range(point_ts[:,j], t_ref, max_compensation_sec)
    return out, valid
```

- **`per_ring`**：同线束点共用该线束扫过中点时刻的 \(T_{\text{rel}}\)，把内层 `j` 循环按 ring 分组，复杂度 \(O(N_{\text{ring}})\)。
- **`frame` / fallback**：`point_ts` 缺失或超 `max_compensation_sec` 时，用帧间量 \( (\Delta R_{\text{frame}},\Delta p_{\text{frame}}) \) 对全帧统一补偿（线性近似），并置 `used_fallback=True` 供 N4 降权。
- 旋转部分用球面插值（slerp）替代向量线性插值，避免大转角时姿态插值失真。

### B.3 N5 `MultiFrameInitializer` —— 手眼 \(AX=XB\) + BA

**输入**：LIO 车体轨迹 \(\{T_{b}(k)\}\)（世界系下各关键帧车体位姿），跨模态匹配得到的相机—雷达对应 \(\{(p^{C}_i \leftrightarrow p^{R}_i)\}\)。

**(a) 手眼标定（相邻两帧车体运动 + 一对相对外参）**：
由第 \(k,k{+}1\) 帧车体运动 \(A_k = T_{b_{k+1}\rightarrow b_k}\) 与观测到的传感器相对运动 \(B_k\) 构成 \(A_k X = X B_k\)（\(X=T^{C}_{R}\)）。用 **Kleinschmidt / 对偶四元数**闭式解：

```python
def solve_hand_eye(A_list, B_list):
    # 经典两步法：先解旋转，再解平移
    M = sum( skew(omega(A)) @ skew(omega(B)) for A,B in zip(A_list,B_list) )
    R_X = rot_from_nullspace(M - 4*eye(3))          # (3,3) 旋转：零空间/SVD 求四元数
    t_X = least_squares(build_translation_system(A_list,B_list,R_X))  # [(R_A-I)|-I]t=-t_A
    return compose(R_X, t_X)                         # X = T^{C->R}
```

其中 \(\omega(\cdot)\) 把旋转矩阵转旋转向量，`skew` 为反对称矩阵。需 \(\ge 2\) 组不平行的旋转轴激励。

**(b) BA 精化（在手眼初值上联合优化外参 + 时间偏移）**：残差含重投影项与点—面几何项：
\[ r^{\text{reproj}}_i = \pi\!\big(T^{C}_{R}\,p^{R}_i\big) - u^{\text{img}}_i,\qquad r^{\text{plane}}_i = n^{\top}\!\big(T^{R}_{C}\,p^{C}_i - q^{\text{plane}}_i\big) \]

```python
def ba_refine(A_list,B_list,matches,inliers):
    T = hand_eye_init                                # 初值 X
    x = [log(T), time_offset]                        # 优化变量(流形上)
    robust = {reproj:'huber', point_plane:'cauchy'}  # 鲁棒核
    for it in range(max_iter):
        r = residuals(reproj + point_plane, x)        # 重投影 + 点面
        J = jacobian(r, x)                            # 解析/数值雅可比
        H = J.T @ (W @ J)                             # 信息矩阵 (供 N4 cond_number)
        d = solve((H + lam*eye(H.shape)), -J.T@(W@r)) # LM: (JᵀWJ+λI)δ=-JᵀWr
        x = manifold_update(x, d)
        if cost_delta < function_tol and grad_norm < grad_tol: break
    return exp_log(x[0]), x[1]                        # T^{C->R}, time_offset
```

- 信息矩阵 \(H=J^{\top}WJ\) 同时供 N4 的 `info_matrix`/`cond_number` 使用。
- **收敛判据**：\(|\Delta \text{cost}|<\) `function_tolerance` 或 \(\lVert g\rVert<\) `gradient_tolerance`；最终外参残差超过 `residual_rot_thresh=0.02` rad / `residual_trans_thresh=0.05` m 则判 `ba_failed`。
- `frozen_imu_extrinsic=True` 时只优化 \(T^{C}_{R}\) 与 `time_offset`，\(T_{\text{imu}\rightarrow\{\text{cam,radar}\}}\) 冻结。

### B.4 N4 `ObservabilityAssessor` —— 信息矩阵 + 条件数 + 加权综合分

```python
def assess(dR_seq, dp_seq, match_outs, info_matrix, sync_out, deskew_out, sw):
    # 1) 运动激励：窗口累计转角 / 累计位移
    rot_excitation   = sum(angle_axis_norm(log(dR)) for dR in dR_seq)   # rad
    trans_excitation = dp_seq.norm(dim=-1).sum(-1)                       # m
    excited = (rot_excitation > min_rot_excitation) & \
              (trans_excitation > min_trans_excitation)
    # 2) 匹配质量
    match_inlier = match_outs['inlier_ratio'] if match_outs else 0.0
    # 3) 信息矩阵可逆性：特征值 -> 条件数
    eig  = eigh(info_matrix)                       # (B,6)
    cond = eig.max(-1) / (eig.min(-1) + eps)        # 条件数
    cond_ok = (cond < max_cond_number) & (eig.min(-1) > eps_eig)
    observability = ( sw['rot']   * clamp(rot_excitation/min_rot_excitation, 0,1)
                    + sw['trans'] * clamp(trans_excitation/min_trans_excitation,0,1)
                    + sw['match'] * clamp(match_inlier/min_match_inlier_ratio,0,1)
                    + sw['cond']  * clamp(1 - cond/max_cond_number, 0,1) )   # [0,1]
    # 4) 与逻辑
    sync_ok   = sync_out['sync_valid']   if sync_out   else True
    deskew_ok = deskew_out['deskew_valid'].all(-1) if deskew_out else True
    converged = match_outs['converged']  if match_outs else True
    can_output = excited & (match_inlier>min_match_inlier_ratio) & cond_ok \
                 & converged & sync_ok & deskew_ok
    return dict(excited=excited, observability=observability, cond=cond,
                can_output=can_output)
```

- 综合分各项先按阈值归一到 \([0,1]\) 再按 `score_weights`（默认 `{rot:.3,trans:.2,match:.3,cond:.2}`）加权，与正文 N4 一致。
- 条件数用对称信息矩阵特征值极比；`min_keyframes` 作为进入评估的前置门槛。

### B.5 损失各项表达式（`CalibrationLoss`）

设某迭代步真值增量由 `T_gt` 与当前 `T_init` 求出，旋转用 \(\log\) 映射到 \(\mathbb{R}^3\)，Huber 函数为 \(\mathcal{H}_\beta\)：

- **标定项 \(L_{\text{calib}}\)**（正文已有）：
  \[ L_{\text{calib}} = \mathcal{H}_{\beta}\!\big(\lVert \log(R^{\top}_{\text{gt}} R_{\text{pred}})\rVert\big) + \lambda \lVert t_{\text{gt}} - t_{\text{pred}}\rVert \]
- **匹配项 \(L_{\text{matching}}\)**（正文已有）：\(-\lambda\) 加权的软对应交叉熵，\(\beta\) 折入总损失。
- **时序平滑项 \(L_{\text{smooth}}\)**（自适应权重 `smooth_weight`）：
  \[ L_{\text{smooth}} = w_{\text{adapt}} \cdot \big\lVert \log\!\big((T_{\text{pred}}^{t-1})^{-1} T_{\text{pred}}^{t}\big)_{\text{rel}} \big\rVert \]
  \(w_{\text{adapt}}\) 由 N6 的 `smooth_weight` 给出：车体运动 `dT_imu` 越大、可观测性越低，越**减小**对外参变化的惩罚（允许慢变被吸收）。
- **初始化一致项 \(L_{\text{init}}\)**（约束初始化器 BA 残差与内点质量）：
  \[ L_{\text{init}} = \text{reproj\_res} + \gamma\,\text{point\_plane\_res} + (1-\text{inlier\_ratio}) \]
  仅在训练初始化器（有离线 LIO 轨迹/真值）或自监督几何残差下回传。
- **可观测性项 \(L_{\text{obs}}\)**（软门控，鼓励高可观测帧多学）：
  \[ L_{\text{obs}} = \big(1 - \text{observability}\big)\cdot \lVert \Delta T_{\text{pred}}\rVert \]
  低可观测帧降低增量幅度，防止网络在激励不足时"硬猜"。
- **去畸变项 \(L_{\text{deskew}}\)**（约束补偿前后残差与 fallback）：
  \[ L_{\text{deskew}} = \lVert p_{\text{deskew}} - p_{\text{ref}}\rVert_{\mathcal{H}} + \eta\cdot \text{used\_fallback} \]

**总损失**（与正文 5.4 / 第九节一致）：
\[ L_{\text{total}} = L_{\text{calib}} + \beta L_{\text{matching}} + \lambda_s L_{\text{smooth}} + \lambda_i L_{\text{init}} + \lambda_o L_{\text{obs}} + \lambda_d L_{\text{deskew}} \]

默认权重：\(\beta=0.1,\ \lambda=0.75,\ \lambda_s=0.1,\ \lambda_i=0.5,\ \lambda_o=0.05,\ \lambda_d=0.1\)（与 YAML `loss` 段对应）。`log(·)` 为 \(SO(3)\)→\(\mathbb{R}^3\) 的对数映射，所有范数按 batch 求均值回传。