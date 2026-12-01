# RC-AutoCalib 报告索引

本目录按数据准备、网络结构和结果展示组织 RC-AutoCalib 相关文档。项目结构总览保留在仓库根目录：[项目结构详细分析.md](../项目结构详细分析.md)。

## 前处理

数据来源、格式转换、训练样本结构和监督信息审计。

- [模型数据格式及输入方式](前处理/模型数据格式及输入方式.md)：真实训练数据要求、目录结构与模型输入契约。
- [数据格式转换说明](前处理/数据格式转换说明.md)：厂商 JSON/PCD 到模型输入格式的转换步骤。
- [IMU 数据预处理说明](前处理/IMU数据预处理说明.md)：H120 前相机、lidar_fairy_top 与 IMU 时间同步、样本输出格式和训练命令。
- [输入数据监督报告](前处理/输入数据监督报告.md)：外参标签、扰动、匹配伪标签和抽稀的来源审计。

## 模型结构

论文复现结构、YAML 网络层图、模块接口及调用方式。

- [RC-AutoCalib 复现说明](模型结构/RC-AutoCalib复现说明.md)：论文方案、五个顶层模块和迭代闭环。
- [自标定算法模型结构](模型结构/自标定算法模型结构.md)：顶层模块职责与 YAML 拓扑概要。
- [自标定算法子模块结构](模型结构/自标定算法子模块结构.md)：二级模块职责和实现口径。
- [网络结构 YAML 驱动说明](模型结构/自标定算法网络结构yaml驱动说明.md)：YAML 层格式、连接引用、解析边界。
- [模块接口说明](模型结构/模块接口说明.md)：顶层/子模块接口、张量形状和配置。
- [模型调用说明](模型结构/模型调用说明.md)：训练、推理、命令行和常见问题。
- [IMU 模型结构改进报告](模型结构/IMU模型结构改进报告.md)：IMU 预积分与 YAML 接入改动、验证记录及未完成的在线初始化/全局校正边界。

## 可视化

训练前后定量指标和投影/BEV 图的生成方法。

- [可视化对比方案](可视化/可视化对比方案.md)：同一输入下的 before/after 对比、图表与验收标准。

## 代码与配置入口

代码文件仍位于仓库根目录及其子包中，以下路径均以项目根目录 `yololite/` 为基准：

- 网络结构：[`cfg/rc_autocalib.yaml`](../cfg/rc_autocalib.yaml)
- 实验/数据配置：[`cfg/rc_autocalib_experiment.yaml`](../cfg/rc_autocalib_experiment.yaml)
- 构建入口：[`nn/tasks.py`](../nn/tasks.py)
- 网络实现：[`nn/modules/rc_autocalib.py`](../nn/modules/rc_autocalib.py)
- 训练入口：[`main.py`](../main.py)
- 数据转换入口：[`convert_manual_calib.py`](../convert_manual_calib.py)
- 可视化入口：[`visualize_calib.py`](../visualize_calib.py)
