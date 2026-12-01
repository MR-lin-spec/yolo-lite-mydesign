# IMU 模型结构改进报告

## 1. 改造目标

本次依据《IMU模型升级评估》与《自标定算法网络结构 YAML 驱动说明》，在保留现有 RC-AutoCalib 五模块 YAML 跟踪层图和旧训练接口的前提下，补齐可运行骨架：IMU 预积分与同步、运动去畸变、可观测性评估、厂外参初始化、跨帧状态机、滑动窗口及周期全局校正接口。真实端到端精度仍受数据逐点时间戳和 LIO/BA 后端是否注入约束；本报告严格区分“已实现模块”和“已验证精度”。

现有训练数据和调用入口仍使用图像、雷达点云、初始外参与真值外参，未提供 IMU 序列、传感器时间戳或多帧同步样本。因此新功能默认关闭；已有训练/推理路径不会被强制迁移。

## 2. 已修改内容

### 2.1 新增 IMU 与时序基础模块

新增 `nn/modules/rc_autocalib_imu.py`，包括：

- `IMUPreintegrator`：校验 `(B,T,6)` IMU 张量和时间戳，要求时间戳严格递增、时间窗口被样本覆盖且时长不超过上限；对窗口端点做线性插值，再以中值角速度/加速度积分输出 `dR`、`dp`、`dv`、`dt`、`valid` 与静止判定。可配置重力轴、噪声参数和静止零偏估计开关。
- `TimeSyncAligner`：应用固定相机-IMU offset，检查时间戳顺序与 IMU 覆盖范围，并返回每个相机时刻对应的 IMU 邻接索引。该实现**没有**实现旋转相关搜索来估计 offset；`estimate_offset` 当前只保留配置语义，不会自动估偏。
- `ObservabilityAssessor`：按旋转/平移激励、匹配内点率、信息矩阵条件数、同步、去畸变和关键帧数量计算观测分数与逐项失败原因。容器前向已调用并返回 `obs_out`；是否把 `can_output` 接入最终输出门控由状态机执行，而不是静默忽略。
- `MotionCompensator`：支持逐点时间、逐帧线性近似和常速度回退，并返回去畸变点云、逐点有效性和回退标记。
- `MultiFrameInitializer`：可接受外部 LIO 输出和厂外 IMU 外参；没有真实相机-IMU/雷达-IMU 外参时不会伪造绝对初始化成功。
- `TemporalStateManager`：维护 UNINIT/INITIALIZING/TRACKING/NEED_REINIT 状态，外参递推只接受上一帧预测，不将车体运动直接乘到外参矩阵。
- `GlobalRefiner`：以距离、时间、停车或回环触发；未注入 LIO/BA 后端时明确返回 `lio_failed`，候选外参只有残差低于阈值才接收。
- `SlidingWindowBuffer`：提供 FIFO、容量、关键帧步长和窗口读取/清空接口，可缓存多帧同步数据供初始化和周期校正使用。

### 2.2 接入模型回归头和容器

修改 `nn/modules/rc_autocalib_submodules.py` 与 `nn/modules/rc_autocalib.py`：

- `RegressionHead.forward` 支持可选 `imu_prior` 与 `obs_score`，只在 `use_imu_prior=True` 时传给参数头。门控对先验正负对称，避免负角速度天然被压制。
- `RCAutoCalib.forward` 保留原有位置参数顺序，并追加可选关键字参数 `imu_seq`、`imu_ts`、`cam_ts`、`point_ts`、`lidar_ts`。传入 `imu_seq` 时必须同时给 `imu_ts` 和 `cam_ts`；输出新增 `imu_out` / `sync_out`（配置启用时）及可选 `window_size`。
- IMU 先验由窗口平均角速度乘窗口时长形成角增量，平移项使用预积分 `dp`；预积分无效或同步无效时先验置零。
- YAML 构建器可实例化 IMU 预积分器、同步器、可观测性评估器与滑窗缓存。原五类网络模块和层图连接规则未改变。

### 2.3 配置调整

修改 `cfg/rc_autocalib.yaml`：

- 添加 `parameters.use_imu_prior`。
- 添加 `preprocess.time_sync_aligner` 与 `preprocess.imu_preintegrator` 配置。
- 添加 `perception.sliding_window_buffer` 与 `perception.observability_assessor` 配置。
- 新增路径默认关闭，保留目前数据集与模型权重的兼容性。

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

骨架已实现但仍须注入真实后端或采集数据的项目：

- 逐点去畸变需要 `(B,N)` 的相对扫描起始时间；本次 LiDAR PCD 未记录逐点时间戳，因此当前只能逐帧常速度回退。
- LIO 后端、跨模态跨帧匹配、手眼标定和 BA 求解尚未注入；`MultiFrameInitializer` 仅在存在厂外相机-IMU/雷达-IMU 外参时提供先验链，且不会伪造收敛质量。
- `TemporalStateManager` 已维护状态码和平滑权重，但持久化跨帧 hidden/state 需外部序列训练入口逐帧调用并保存，不能在每个 batch 内独立假设连续。
- `GlobalRefiner` 已实现触发、残差和拒收逻辑，但只有注入真实 LIO/BA 候选后才能进行校正。
- 时间偏移旋转相关搜索、完整协方差传播、零偏状态估计和真实优化型手眼/BA 求解仍未实现。

原因是仓库当前数据没有逐点扫描时间戳，也没有已验证的 LIO/BA 依赖或后端接口。要完成在线全链路，应先解析逐点时间戳并接入厂外相机-IMU/雷达-IMU 外参，再选定并注入 LIO 和优化求解器，最后进行真实序列端到端测试。

另需在实车数据接入时核实重力方向：设计稿规定 `gravity_axis=1` 并从加速度中减去正向重力，但附录样例提到静止 `acc.y≈-9.86`。两者符号可能不一致；当前实现遵循积分伪代码的正轴重力约定，未自动推断传感器坐标系符号。

## 5. 验证记录

使用 Conda 环境 `yolo26deep`（Python 3.12.4）完成以下检查：

- `rc_autocalib_imu.py`、容器、主入口和预处理脚本均通过 `py_compile`。
- 增强模块聚焦冒烟通过：运动补偿、可观测性、初始化、状态机和未触发周期校正均可运行。
- 完整小尺寸模型前向返回 `(2,4,4)`；合成静止输入按阈值返回 `can_output=False`，证明拒收逻辑实际生效。
- 真实预处理批次张量形状验证通过：图像 `(2,3,128,224)`、LiDAR `(2,4096,4)`、辅助 LiDAR `(2,4096,3)`、IMU `(2,6,6)`、IMU 时间 `(2,6)`、相机时间 `(2,1)`。
- 真实序列重新预处理得到 80 个样本、0 个跳过；逐点时间戳、真实 LIO/BA 候选和厂外相机-IMU/雷达-IMU 外参未纳入本次数据，相关精度未宣称验证。

## 6. 变更文件

- `nn/modules/rc_autocalib_imu.py`：新增 IMU/时序、去畸变、可观测性、初始化、状态机、滑窗和周期校正组件。
- `nn/modules/rc_autocalib.py`：接入容器前向、点云替换、诊断输出和 YAML 装配。
- `nn/modules/rc_autocalib_submodules.py`：保留并完善 IMU 先验门控。
- `main.py`：补充感知模块默认配置接线。
- `data/preprocess_imu_sequence.py`：补充逐点时间戳可用性和后端状态元数据。
- `cfg/rc_autocalib.yaml`：增加默认关闭的感知与校正配置段。
