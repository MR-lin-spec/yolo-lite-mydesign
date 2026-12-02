# IMU 模型结构改进报告

## 1. 改造目标

本次依据《IMU模型升级评估》与《自标定算法网络结构 YAML 驱动说明》，在保留现有 RC-AutoCalib 五模块 YAML 跟踪层图和旧训练接口的前提下，补齐可运行骨架：IMU 预积分与同步、运动去畸变、可观测性评估、厂外参初始化、跨帧状态机、滑动窗口及周期全局校正接口。真实端到端精度仍受数据逐点时间戳和 LIO/BA 后端是否注入约束；本报告严格区分“已实现模块”和“已验证精度”。

现有训练数据和调用入口仍使用图像、雷达点云、初始外参与真值外参，未提供 IMU 序列、传感器时间戳或多帧同步样本。因此新功能默认关闭；已有训练/推理路径不会被强制迁移。

## 2. 已修改内容

### 2.1 新增 IMU 与时序基础模块

新增 `nn/modules/rc_autocalib_imu.py`，包括：

- `IMUPreintegrator`：校验 `(B,T,6)` IMU 张量和时间戳，要求时间戳严格递增、时间窗口被样本覆盖且时长不超过上限；对窗口端点做线性插值，再以中值角速度/加速度积分输出 `dR`、`dp`、`dv`、`dt`、`valid` 与静止判定。可配置重力轴、噪声参数和静止零偏估计开关。
- `TimeSyncAligner`：检查时间戳顺序与 IMU 覆盖，返回每个相机时刻的 IMU 邻接索引；`estimate_offset=True` 时通过 IMU 角速度与相机/雷达旋转序列的滑动相关搜索固定 offset，未给旋转序列时退化为 `clock_offset_init`，并输出 `rot_corr`/`sync_valid`。
- `ObservabilityAssessor`：按旋转/平移激励、匹配内点率、信息矩阵条件数、迭代收敛、同步、去畸变和关键帧数量计算观测分数与逐项失败原因。容器现把 `match_outs`、`info_matrix`、`T_steps` 传入，`can_output` 与状态机共同决定 `T_final` 是否输出。
- `MotionCompensator`：实现 `per_point`/`per_ring`/`frame` 三种模式，按 IMU 帧间运动增量插值到参考时刻，支持 `T_imu_radar` 链式变换、常速度回退、逐点有效性与 `used_fallback` 标记。
- `MultiFrameInitializer`：实现 IMU 预积分 + 点云 ICP 的轻量 LIO 退化路径、手眼 `AX=XB` 闭式解和 LM/BA 精化（重投影、点面残差、信息矩阵、时间偏移状态）；无真实厂外相机-IMU 外参或后端时不伪造绝对标定成功。
- `TemporalStateManager`：维护 UNINIT/INITIALIZING/TRACKING/NEED_REINIT 状态，外参递推只接受上一帧预测，不将车体运动直接乘到外参矩阵；新增基于初始化基准的 `drift_est`、连续坏帧计数、YAML `transitions` 阈值和 hidden 持久化。
- `GlobalRefiner`：以距离、时间、停车或回环触发；可调用外部 LIO 后端或基于窗口匹配的 BA 产生候选，未注入后端/匹配时明确返回 `lio_failed`，候选外参只有残差低于阈值才接收。
- `SlidingWindowBuffer`：提供 FIFO、关键帧步长、`get_window(K, mode, t_start, t_end)`、`get_imu_window`、`accumulated_distance`、`is_stopped` 和清空接口，缓存多帧同步数据供初始化和周期校正使用。

### 2.2 接入模型回归头和容器

修改 `nn/modules/rc_autocalib_submodules.py` 与 `nn/modules/rc_autocalib.py`：

- `RegressionHead.forward` 支持可选 `imu_prior` 与 `obs_score`，参数头提供 `add`/`gate`/`concat` 三种融合方式，返回 `gate_value`/`T_inc_raw`；门控对先验正负对称，避免负角速度天然被压制。
- `RCAutoCalib.forward` 保留原有位置参数顺序，并追加可选关键字参数 `imu_seq`、`imu_ts`、`cam_ts`、`point_ts`、`lidar_ts`、`mode`、`frame_idx`、`reset`、`rot_seq_cam`、`rot_seq_lidar`、`ring`、`init_matches`、`refine_matches`、`backend_out`、`trigger`。传入 `imu_seq` 时必须同时给 `imu_ts` 和 `cam_ts`。
- 容器现按分层状态机执行：时间同步 → 预积分 → 去畸变 → 滑窗缓存 → 初始化器（UNINIT/online）→ 跟踪迭代 → 观测评估 → 状态更新 → 周期校正。输出新增 `T_pred`、`delta_T`、`state`、`can_output`、`T_final`（`strict_output=True` 且不可输出时为 `None`）以及各诊断字典。
- IMU 先验由窗口平均角速度乘窗口时长形成角增量，平移项使用预积分 `dp`；预积分无效或同步无效时先验置零。
- YAML 构建器支持 `default → profile → runtime` 合并、独立 `initializer`/`state_machine`/`refiner`/`loss` 段、构建期依赖校验和 `train`/`deploy` 两份 profile。原五类网络模块和层图连接规则未改变，并支持 `imu_prior`/`obs_score` 层引用。

### 2.3 配置调整

修改 `cfg/rc_autocalib.yaml`：

- `model` 段新增 `profile`、`init_mode`、`strict_output`、`enable_*`。
- `parameters` 段新增 `use_imu_prior`、`imu_prior_fuse`、`obs_gate`、`T_imu_radar`、`T_cam_imu`、`T_radar_imu`。
- `preprocess` 段包含时间同步、预积分和运动补偿；`perception` 段包含滑窗与可观测性评估。
- 新增独立 `initializer`、`state_machine`、`refiner`、`loss` 段和 `profiles`（`full`/`tracking_only`/`debug`），并新增 `cfg/rc_autocalib_train.yaml`、`cfg/rc_autocalib_deploy.yaml`。
- 默认 profile 为 `tracking_only`，初始化器与全局校正器默认关闭，保留目前数据集与模型权重的兼容性。

## 3. 输入与输出约定

启用预积分后调用示例：

```python
out = model(
    image, radar_pc, T_init,
    lidar_pc=lidar_pc,
    gt_T=gt_T,
    imu_seq=imu_seq,  # (B,T,6): [wx, wy, wz, ax, ay, az]
    imu_ts=imu_ts,    # (B,T), seconds, monotonic
    cam_ts=cam_ts,    # (B,T_cam), seconds
)
```

IMU 单位约定沿用设计文档：陀螺仪为 rad/s、加速度为 m/s²、时间戳为秒。`imu_out["valid"] == False` 表示积分区间无效，下游先验会屏蔽。时间戳 offset 的符号定义由 `TimeSyncAligner` 当前实现固定为 `cam_ts_aligned = cam_ts + clock_offset_init`，部署前须用真实设备时钟定义核实。

## 4. 当前边界与仍需接入的外部后端

代码链路已补齐，但仍须注入真实后端或采集数据的项目：

- 逐点去畸变需要 `(B,N)` 的相对扫描起始时间；本次 LiDAR PCD 未记录逐点时间戳，因此当前只能走 `frame` 模式或常速度回退，`used_fallback=True`。
- 已实现轻量 LIO 退化（IMU 预积分 + 点云 ICP）、手眼闭式解和 LM/BA 精化，但没有经过验证的 FAST-LIO/LIO-SAM 或 Ceres/g2o 后端；缺少真实跨模态对应时 BA 不会凭空产生重投影残差。
- 缺少厂外相机-IMU/雷达-IMU 外参时，初始化器走 `hand_eye_only` 或 `insufficient_*`，不会声明绝对外参成功；手眼结果只作为雷达-IMU 先验链的一环。
- `TemporalStateManager` 已持久化状态、baseline 和 hidden，但训练入口仍是“每 batch 一帧”的调用方式；`--clip-len` 只保证样本按时间排序分组，滑窗按 forward 次数累积，不等同于真正的逐帧序列采样。
- `GlobalRefiner` 的触发、残差拒收和 BA 候选路径已实现，但没有后端/匹配时仍返回 `lio_failed`，不能据此宣称长期漂移被抑制。
- 预积分协方差为对角近似；时间偏移搜索依赖外部视觉/LiDAR 旋转序列，本批数据未提供，因此仍退化为固定 offset。

原因是仓库当前数据没有逐点扫描时间戳，也没有已验证的 LIO/BA 依赖、后端接口或厂外 IMU 外参。要完成在线全链路，应先解析逐点时间戳并接入厂外相机-IMU/雷达-IMU 外参，再选定并注入 LIO 和优化求解器，最后进行真实序列端到端测试。

重力符号现由 `gravity_sign` 显式配置，本批数据按静止 `acc.y≈-9.83 m/s²` 取 `-1`；换车或换安装方向仍需重新核实，代码不会自动推断符号。

## 5. 验证记录

使用 Conda 环境 `yolo26deep`（Python 3.12.4）完成以下检查：

- `rc_autocalib_imu.py`、容器、参数头、主入口和 YAML 均通过语法检查。
- 真实预处理数据（`train/xhf003_202611261709_m/rc_autocalib_imu_preprocessed`，80 个样本）训练冒烟通过：`--model-config cfg/rc_autocalib_train.yaml --steps 2`，前向得到 `T_final/T_pred/delta_T/can_output` 与 6 项损失；可观测性不足时 `T_final=None`、`can_output=False`。
- Full profile 连续 5 次前向验证通过：`--model-config cfg/rc_autocalib_deploy.yaml --steps 5`，滑窗累积到 5 帧后初始化器实际调用手眼求解，状态由 `insufficient_keyframes` 转为 `insufficient_excitation`；周期校正因缺后端返回 `lio_failed`，未伪造校正成功。
- 旧 smoke 路径（`train/train_old`）回退验证通过：无 IMU 时 `can_output=True`，`T_final` 正常返回，旧训练入口无回归。
- 真实批次形状验证通过：图像 `(B,3,128,224)`、LiDAR `(B,4096,4)`、IMU `(B,6,6)`、IMU 时间 `(B,6)`、相机时间 `(B,1)`。
- 仍未验证：逐点去畸变、真实 LIO/BA 后端、厂外 IMU 外参链和端到端精度；手眼结果在当前静止/弱激励数据上未通过可观测性门槛。

## 6. 变更文件

- `nn/modules/rc_autocalib_imu.py`：补齐旋转相关时间同步、逐点/逐环/帧级去畸变、手眼+BA 初始化、漂移状态机、完整滑窗接口和 BA 周期校正。
- `nn/modules/rc_autocalib.py`：状态机化容器前向、输出门控/`delta_T`、六项损失与分层 YAML 合并/依赖校验。
- `nn/modules/rc_autocalib_submodules.py`：参数头支持 `add/gate/concat` 融合与 `T_inc_raw`。
- `main.py`：支持 `--model-config`/`--clip-len`，记录新增损失与 `init_status`/`refiner_status`。
- `cfg/rc_autocalib.yaml`、`cfg/rc_autocalib_train.yaml`、`cfg/rc_autocalib_deploy.yaml`：分层配置、profile 与独立初始化/状态机/校正/损失段。
- `data/preprocess_imu_sequence.py`：补充逐点时间戳可用性和后端状态元数据（本轮未改）。
- `report/前处理/IMU数据预处理说明.md`：同步训练命令与当前能力边界。
