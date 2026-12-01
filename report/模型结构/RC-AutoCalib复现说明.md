# RC-AutoCalib 端到端雷达-相机自动标定网络 —— 复现说明

> 论文：RC-AutoCalib: An End-to-End Radar-Camera Automatic Calibration Network（arXiv:2505.22427v1）
> 目标：在线、无标定物地估计并修正 3D 毫米波雷达与相机之间的外参（旋转 + 平移）。
> 项目内实现：`nn/modules/rc_autocalib.py`、`nn/modules/rc_autocalib_submodules.py`；
> 网络层图见 [`cfg/rc_autocalib.yaml`](../../cfg/rc_autocalib.yaml)，YAML 解析方式见
> [网络结构 YAML 驱动说明](自标定算法网络结构yaml驱动说明.md)；所有报告见[report/README.md](../README.md)。

## 一、输入

下文是论文与接口层面的张量约定。当前实现中 `DataTransform` 生成全分辨率 FV/BEV 投影图，
`FeatureExtractor` 再做约 8 倍下采样；特征 token 数可能因输入尺寸取整、`max_tokens` 池化而变化。
实现接口与层图以[模块接口说明](模块接口说明.md)和[网络结构 YAML 驱动说明](自标定算法网络结构yaml驱动说明.md)为准。

网络每次前向（每个迭代步）接收四类张量。符号约定：`B`=batch，`Hs,Ws = H//8, W//8`（FV 特征分辨率），`Hb,Wb`=BEV 栅格（如 200×200），`Hbs,Wbs = Hb//8, Wb//8`，`C`=特征通道（如 256），`N`=迭代步数（3）。张量按 `(B, C, H, W)` 通道优先记。

| 输入 | 形状 / 类型 | 说明 |
|---|---|---|
| `image` | `(B, 3, H, W)` | RGB 图像（如 900×1600） |
| `radar_pc` | `(B, N_r, D_r)` | 雷达点云，D_r 含 x,y,z + 强度/径向速度等 |
| `T_init` | `(B, 4, 4)` | 当前外参（粗标值或上一轮迭代更新值），[R｜t] |
| `lidar_pc` | `(B, N_l, D_l)` | 仅训练期用于抗噪匹配器构造真值，推理不需要 |

## 二、网络结构（整体架构 + 迭代闭环）

端到端、可迭代（iterative）标定网络。数据流：

```
image / radar_pc / T_init
   → ① DataTransform   双视角表征（FV 正视图 + BEV 俯视图）
   → ② FeatureExtractor 双分支双视图特征（4 组，下采样 8 倍）
   → ③ FeatureMatching  FV / BEV 各一套匹配（MCA + 显式匹配监督；FV 多挂抗噪匹配器）
   → ④ SelectiveFusion  FV/BEV 自适应加权融合（SKNet 式通道注意力）
   → ⑤ RegressionHead   LSTM 自回归输出增量外参 T_inc
   → 反馈：T_init = T_init · T_inc，回到 ① 重新投影
   →（迭代 N=3 步收敛）
   → T_final
```

顶层 = **5 类功能模块 + 1 个迭代闭环**（FeatureMatching 在 FV/BEV 两路各实例化一次，
所以层图实际有 6 个模块实例）。闭环由最外层容器 forward 控制，实际模块顺序与张量来源
由 YAML 层图声明，而非在工厂中固定写死。
设计针对性：BEV 抗高程噪声、FV 保语义 → 选择性融合取长补短 → MCA 解决雷达稀疏 → 显式匹配监督 + 抗噪匹配器学清对应关系。

## 三、模块（顶层 5 个）

| # | 模块 | 含义 | 可学习参数 | 输入 → 输出（形状） |
|---|---|---|---|---|
| 1 | `DataTransform` | 把图像与雷达投成 FV/BEV 双视角表征 | 否（几何投影 + 冻结预训练深度模型） | `image, radar_pc, T` → `IFV_R(B,1,Hs,Ws)`、`IBEV_R(B,1,Hbs,Wbs)`、`IFV_I`、`IBEV_I`、`rgb(B,3,Hs,Ws)`、真值匹配 mask |
| 2 | `FeatureExtractor` | 双分支 + 语义增强，提 4 组特征 | 是 | views 字典 → `FV_R/FV_I (B,C,Hs,Ws)`、`BEV_R/BEV_I (B,C,Hbs,Wbs)` |
| 3 | `FeatureMatching` | 每个视图内找图像↔雷达特征对应 | 是 | `F_r,F_i (B,C,Hf,Wf)`(+gt) → `F_match(B,C)`、`P(B,m,m)`、`sigma_r/sigma_i(B,m,1)`，m=Hf·Wf |
| 4 | `SelectiveFusion` | FV/BEV 按可靠性自适应加权融合 | 是 | `F_BEV(B,C), F_FV(B,C)` → `F_select(B,C)` |
| 5 | `RegressionHead` | LSTM 自回归输出旋转+平移增量 | 是 | `F_select(B,C)` → `T_inc(B,4,4)` |

**第 6 个 · 迭代闭环（容器 `RCAutoCalib`）**：forward 内 `for i in range(3)`：变换→提特征→FV/BEV 匹配→融合→回归头出 `T_inc`→`T_init = T_init @ T_inc`。出 `T_final(B,4,4)` 与 `loss`。

## 四、子模块（二级，按顶层归类）

### 1. DataTransform
- **DepthEstimator**：冻结 DepthAnything(相对深度)+ZoeDepth(度量深度)，`requires_grad_(False)`；显存紧时深度图 detach。
- **RadarProjector**：Eq.1 转相机系后，FV 用相机内参（像素值=深度 z）、BEV 用预定义 K'（像素值=离地高度）；栅格化用 `scatter_reduce`（FV 取最近深度 amin / BEV 取最大高度 amax）。
- **PseudoBEVProjector**：Eq.3 由深度反投影造伪点云，再乘同一套 K' 投成伪 BEV；像素值口径必须与雷达 BEV 一致。

### 2. FeatureExtractor
- **RadarBackbone**：ResNet 前 3 block，stem 改 `in_channels=1`，从零训练（不加载 ImageNet），末层 1×1 投影到 C。
- **ImgDerivConv**：图像衍生图（深度图/伪 BEV）仅 2 层 conv（stride 累计 8×）。
- **SemanticBackbone**：ImageNet 预训练 ResNet18 前 3 block（此处预训练有益），128 通道→1×1 投影到 C。
- **SemanticFuse**：语义特征逐元素相加融进 FV_I，带残差。

### 3. FeatureMatching（FV/BEV 各一套，FV 多挂抗噪匹配器）
- **CrossAttention(MCA)**：Eq.6–8，交叉注意力分数 `a=K_I^T·K_R`；双向 softmax 加权；Θ 精炼 = concat→FFN(LayerNorm→Linear→GELU→Linear)→残差加回；残差卷积聚合（1 层 conv + 2 层 conv 相加→leakyReLU→MLP）出 `(B,C)`。
- **MatchHead**：LightGlue 式，Eq.10 相似度 `S=d_I·d_R^T`（描述子 L2 归一）、Eq.11 可匹配性 σ=Sigmoid(Linear)、Eq.9 分配矩阵 `P=σ_I^T⊙σ_R⊙softmax(S)⊙softmax(S^T)`，用真值 M 监督、正负样本 λ=0.75 平衡。
- **NoiseResistantMatcher（仅 FV，无参数）**：Eq.12–14 LiDAR 自适应 3D 包围盒，高度 `h_B=2(δ+Δs)`、宽 `w_B=R·sinθ(1−cosφ)+2Δs`、深 `d_B=R·cosθ(1−cosφ)+2Δs`，盒心偏移 `(Δx/2,0,Δz/2)`；盒内 LiDAR 点数>τ 判可靠。仅训练期用 LiDAR。

### 4. SelectiveFusion
- **CompactDescriptor**：Eq.15 `z = Linear+BN+leakyReLU(F_BEV+F_FV)`。
- **ChannelAttention**：SKNet 式双路，由 z 各生成 FV/BEV 一组通道权重(Linear+Sigmoid)，`F_select = w_BEV·F_BEV + w_FV·F_FV`。

### 5. RegressionHead
- **ActionLSTM**：借 CalibDepth 序列解码器，融合特征初始化隐状态，长度 N=3 自回归，`batch_first=True`。
- **ParamHead**：rot(轴角 3)/trans(3) 各 Linear(hidden→3)；rot 输出乘小尺度系数（如 0.1）利于稳定收敛。
- **rodrigues（工具）**：旋转向量→R，与 t 拼成 `T_inc(B,4,4)`。

## 五、输出

- **最终输出**：`T_final (B,4,4)` —— 修正后的雷达→相机外参（旋转 R + 平移 t）。
- **训练期辅助输出**：每视图分配矩阵 `P`、可匹配性 `sigma_r/sigma_i`，供匹配损失监督。
- **损失**：`L_total = L_calib + β·L_matching`（β=0.1）。
  - `L_matching`：Eq.16–19 负对数似然（基于 P、σ 与真值 M、不可匹配标签 N，λ=0.75 平衡），对每个迭代步累加，`L_M^bev + L_M^fv`。
  - `L_calib`：沿用 CalibDepth 标定损失，约束每步迭代逼近真值、防发散。

## 六、细节要点与陷阱（复现关键）

**数据/投影**
1. `z≤0` 的雷达点先丢弃；投影坐标越界先 clamp 再 scatter，避免索引越界。
2. FV 取最近深度（amin）、BEV 取最大高度（amax），栅格化口径要与"像素值语义"匹配。
3. 伪 BEV 与雷达 BEV 的投影矩阵 K'、像素值物理含义必须完全一致，否则两图无法逐像素比较。

**特征**
4. 雷达支 ResNet 不能加载 ImageNet（消融显示对雷达有害）；语义支 ResNet18 要加载预训练。
5. 四组特征分辨率统一下采样 8 倍，保证 MCA 与融合时空间对齐。

**匹配**
6. MCA 注意力矩阵是 `m×m`（m=Hf·Wf 很大），显存吃紧时先自适应池化缩小 m。
7. MatchHead 分配矩阵：行 softmax 与列 softmax 各算一次再相乘（Sinkhorn 式双向归一），不要漏一项。
8. 抗噪匹配器盒尺寸随高程/方位角与误差自适应，向量化 box-membership 或 cKDTree 统计盒内 LiDAR 点数。

**回归/迭代**
9. rodrigues：`θ≈0` 时 `sinθ/θ` 数值不稳，需 clamp+eps 或泰勒级数兜底。
10. rot 输出加小尺度系数利于前几步稳定；迭代步数固定 N=3，每步都算一次 loss 并累加。

**训练**
11. 深度估计模型全程冻结、不参与反传，必要时深度图 detach。
12. LiDAR 只在训练期为抗噪匹配器提供真值，推理时完全不依赖。
13. 主评测数据集 nuScenes（深度 0–200m）；泛化验证 aiMotive、KITTI。

## 七、串接顺序（一句话贯穿）

DataTransform(DepthEstimator → RadarProjector / PseudoBEVProjector) → FeatureExtractor(RadarBackbone + ImgDerivConv + SemanticBackbone + SemanticFuse) → FeatureMatching(CrossAttention → MatchHead；FV 套先过 NoiseResistantMatcher) → SelectiveFusion(CompactDescriptor → ChannelAttention) → RegressionHead(ActionLSTM → ParamHead → rodrigues) → 外层循环迭代 3 步输出 T_final。

---