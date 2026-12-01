# IMU 模型结构改进报告

## 1. 改造目标

本次依据《IMU模型升级评估》与《自标定算法网络结构 YAML 驱动说明》，在保留现有 RC-AutoCalib 五模块 YAML 跟踪层图和旧训练接口的前提下，加入可选的 IMU 预积分、时间戳覆盖检查、运动先验与滑动帧缓存基础能力，并记录完整升级方案与当前实现边界。

现有训练数据和调用入口仍使用图像、雷达点云、初始外参与真值外参，未提供 IMU 序列、传感器时间戳或多帧同步样本。因此新功能默认关闭；已有训练/推理路径不会被强制迁移。

## 2. 已修改内容

### 2.1 新增 IMU 与时序基础模块

新增 `nn/modules/rc_autocalib_imu.py`，包括：

- `IMUPreintegrator`：校验 `(B,T,6)` IMU 张量和时间戳，要求时间戳严格递增、时间窗口被样本覆盖且时长不超过上限；对窗口端点做线性插值，再以中值角速度/加速度积分输出 `dR`、`dp`、`dv`、`dt`、`valid` 与静止判定。可配置重力轴、噪声参数和静止零偏估计开关。
- `TimeSyncAligner`：应用固定相机-IMU offset，检查时间戳顺序与 IMU 覆盖范围，并返回每个相机时刻对应的 IMU 邻接索引。该实现**没有**实现旋转相关搜索来估计 offset；`estimate_offset` 当前只保留配置语义，不会自动估偏。
- `ObservabilityAssessor`：按旋转/平移激励、匹配内点率、信息矩阵条件数、同步和去畸变有效性计算观测分数与 `can_output` 判据。此类已可独立调用，但当前容器尚未用它门控最终外参输出。
- `SlidingWindowBuffer`：提供有容量上限的 FIFO 帧缓存和窗口读取/清空接口；当前不做关键帧抽样、IMU 跨帧拼接或里程累计。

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

## 4. 当前尚未实现的部分

本次没有实现或声称已经实现以下设计项：

- `MotionCompensator` 逐点/逐线束去畸变；容器接收的 `point_ts` 暂未消费。
- `MultiFrameInitializer`、LIO/ICP、手眼标定、跨模态跨帧匹配与 BA 求解。
- `TemporalStateManager` 跨调用持久状态、自动从未知外参初始化、失败回退及重初始化。
- `GlobalRefiner` 周期全局校正和漂移闭环。
- 可观测性判据对 `T_final` 的严格输出屏蔽。
- 时间偏移的旋转相关搜索、IMU 协方差传播和完整零偏状态估计。

原因是仓库当前训练/推理数据没有同步 IMU 多帧输入，也没有 LIO/BA 求解依赖或后端接口。直接创建“成功”的初始化结果会违反设计文档中单帧不可观的约束。要完成在线全链路，下一步应先完成数据采集/解析与时间戳对齐，再选定并接入 LIO 和 BA 后端，最后补充状态机集成与带真实序列的端到端测试。

另需在实车数据接入时核实重力方向：设计稿规定 `gravity_axis=1` 并从加速度中减去正向重力，但附录样例提到静止 `acc.y≈-9.86`。两者符号可能不一致；当前实现遵循积分伪代码的正轴重力约定，未自动推断传感器坐标系符号。

## 5. 验证记录

使用 Conda 环境 `yolo26deep`（Python 3.12.4）完成以下检查：

- 新增 IMU 模块和容器相关文件的 Pylance 语法检查通过。
- 恒定角速度下，非采样点窗口端点插值后的旋转积分结果与期望值一致。
- IMU 时间窗口有效性、固定时间对齐索引与低运动激励判定的聚焦冒烟检查通过。
- 默认关闭的 YAML 模型构建通过；启用 IMU 预积分、时间同步、滑窗及回归先验的配置模型构建通过。
- 未运行完整训练或实车端到端测试；当前数据管线缺少本次新增路径所需的 IMU 数据。

## 6. 变更文件

- `nn/modules/rc_autocalib_imu.py`：新增 IMU/时序组件。
- `nn/modules/rc_autocalib.py`：接入容器、回归头和 YAML 装配。
- `nn/modules/rc_autocalib_submodules.py`：增加 IMU 先验门控。
- `cfg/rc_autocalib.yaml`：增加默认关闭的配置段。
- `report/模型结构/自标定算法网络结构yaml驱动说明.md`：同步配置语义与能力边界。
- `report/模型结构/IMU模型结构改进报告.md`：本文。
