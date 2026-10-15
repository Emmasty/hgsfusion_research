# VoD 在线 Diffusion 与来源感知融合：技术交接

更新于 2026-10-15（北京时间）。供没有此前对话记录的新会话使用。这里记录已实现的代码、已产生的实验结果、未解决的问题和下一步；**不要把观察到的相关性写成模块带来的因果收益**。

## 一句话说明当前任务

以 HGSFusion/RHGM 的 VoD 3D 检测实现为对照，研究 **真实 4D 雷达点锚定的在线深度残差扩散**，并设计能够区分真实雷达点与生成点的 **雷达–相机融合**。目标是让生成点对检测有可重复的实际收益，而不只是增加点数或改善可视化密度。当前最新方案已完成一次 25 epoch 全量训练和 VoD `val` 评测，收益仍未得到可靠确认。

工作目录：`/home/zhangyan/code/hgsfusion-research`；当前分支：`research/dif_fusion`。多个核心文件仍有未提交的修改或未跟踪的新文件，操作前先看 `git status`，不要覆盖、重置或直接 `git add .`。

## 1. 用户已经确定的技术约束

- 新方法从**真实雷达回波**构造候选。RHGM 只作为比较基线，不作为新方法的生成模块、输入深度或回退目标。
- LiDAR 是训练时的稀疏深度监督及分析用参考；验证/推理时不读取 LiDAR 深度。当前扩散干净样本 `x0` **不是 LiDAR 点云**，而是冻结基础预测器的代理残差。
- 图像分割是条件，不能作为雷达点能否生成的唯一硬门槛。即使 Mask2Former 漏检，只要真实雷达锚点有效，仍允许生成候选。
- 不采用 YOLOv5。当前分割模型为预计算的 Cityscapes Mask2Former Swin-L；暂不要求与检测器同卡实时运行。
- 当前希望移除 HGSFusion 的 DSM/RadarOccupancy，在来源感知融合中保留图像自身的 BEV 路径；不要把普通局部注意力的失败误解为所有来源感知注意力都无效。
- 未明确要求时，**不要自行启动训练、分割或大规模评测**；先说明准备执行的具体代码、指令、输入输出及目的。本交接只做了只读核查并写本文档。

## 2. 数据与实际模型流程

| 环节 | 当前实现与位置 | 需要牢记的细节 |
| --- | --- | --- |
| 数据读取 | [`pcdet/datasets/kitti/vod_dataset.py`](../pcdet/datasets/kitti/vod_dataset.py) | `ONLINE_DIFFUSION=True` 时读取原始雷达点而不读取 RHGM 离线 `.pkl.npy` 虚拟点。训练集另外构建 LiDAR 投影深度图；验证/推理不构建该监督图。 |
| 分割条件 | [`diffusion_online/prepare_masks.py`](../diffusion_online/prepare_masks.py)、`data/vod_radar_5frames/training/mask2former_swinL_t03/` | 预计算 Swin-L 实例掩码；`soft_score` 是实例分数乘二值掩码后的 0–255 图，**不是校准过的逐像素概率**。实例导出阈值为 0.3。官方 train/val 图像都可以各自做纯图像推理，不等于使用 val 标签训练。 |
| 在线点生成 | [`pcdet/models/backbones_3d/vfe/online_radar_diffusion.py`](../pcdet/models/backbones_3d/vfe/online_radar_diffusion.py) | 每帧最多 256 个真实锚点，每锚点 4 个球坐标高斯候选；一维扩散修正的是候选的**相机 Z 深度**，沿相机射线恢复 XYZ；残差受 3 m 三维幅度约束。训练 4 步、评测 8 步采样。原始雷达点始终保留。 |
| 扩散条件与损失 | 同上；基础网络在 [`diffusion_test/radar_prior_model.py`](../diffusion_test/radar_prior_model.py)；一维去噪器在 [`diffusion_debug01/oned_model.py`](../diffusion_debug01/oned_model.py) | 条件包含雷达属性、雷达邻域、图像 patch、候选几何、掩码分数及图像质量。冻结基础预测器给出停止梯度 `x0`，去噪器继续训练。LiDAR 用投影像素附近 **2 px** 的最近有效深度监督，另排除超过几何残差上限的配对。当前损失为 `0.1 × noise MSE + 0.1 × LiDAR smooth-L1`，再加检测损失；图像条件训练丢弃概率 0.15。 |
| 点与特征 | [`pcdet/models/backbones_3d/vfe/fusion_vfe.py`](../pcdet/models/backbones_3d/vfe/fusion_vfe.py)、[`pcdet/models/detectors/caddn.py`](../pcdet/models/detectors/caddn.py) | 点在 detector 的 forward 中在线生成，然后送雷达编码器。生成点继承锚点 RCS/Doppler/time 作为网络上下文，**不是新的真实雷达测量**；最后两维标志区分真实/虚拟。检测损失和扩散辅助损失共同优化。 |
| 新融合 | [`pcdet/models/fusion/fusion_after_bev_anchor_groups.py`](../pcdet/models/fusion/fusion_after_bev_anchor_groups.py)、[`pcdet/models/backbones_3d/vfe/image_bev_projector.py`](../pcdet/models/backbones_3d/vfe/image_bev_projector.py) | 真实点与生成点分别编码；以真实锚点为 query，对其生成候选做带几何置信度的注意力，并保留真实点自身选项；稀疏更新散射至 BEV，与门控的雷达/图像 BEV 合并。相机体素到 BEV 的投影还在，但旧 DSM/RadarOccupancy 不在最新配置中。 |
| 当前完整配置 | [`tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_source_fusion.yaml`](../tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_source_fusion.yaml) | 全量 train 5,139 帧、val 1,296 帧、25 epoch；四卡 DDP、总 batch 4（每卡 1）、SyncBN 和 AMP。 |

**数据集命名易混淆：**当前配置中的 `DATA_SPLIT.test: val` 与 `kitti_infos_val.pkl` 指 VoD 有标签验证集，不是独立的隐藏标签 `testing`。`test_data_dif/` 是从官方 **train** 抽出的本地诊断子集，也不是官方测试集。验证集图像预计算掩码可用于推理；验证标签及 LiDAR 监督不得进入推理输入。

## 3. 迭代经过与已确认的诊断

1. 早期逐像素/实例深度扩散在可视化中比 RHGM 点多，但点列成轨迹、深度误差大；四列图的候选、锚点、LiDAR 配对规则并不总是相同，不能凭视觉密度或不配对的 MAE 判断扩散有效。
2. [`diffusion_debug01/README.md`](../diffusion_debug01/README.md) 固定同一批候选和 LiDAR 匹配后，一维方案的 5,653 条配对 MAE：雷达先验 **9.07 m**、确定性修正 **8.49 m**、确定性修正加噪 **8.52 m**、一维扩散 **8.56 m**。旧三维扩散造成候选投影中位漂移 **54.06 px**；一维沿相机射线修正基本消除了横向投影漂移。结论是参数化改进了几何一致性，**扩散本身尚未证明优于确定性修正**。这些数字来自官方 train 中的 4 个本地留出帧，不能当官方 val 指标。
3. 初版 Swin-L 掩码比 R50 更适用于当前图像，但仍有漏检与疑似误检，例如 [`01487 掩码预览`](../test_data_dif/plots/01487_mask_preview.png) 中成排自行车漏分、[`07496 掩码预览`](../test_data_dif/plots/07496_mask_preview.png) 中大面积粉色区域。00544 的镜面反射点也说明图上看似“覆盖目标”并不等于几何正确。当前不应仅靠全局阈值修这些情况。
4. 普通 **局部 BEV 跨模态注意力**实验保留了旧 RadarOccupancy/DSM，替换了最终融合层；其 Pedestrian AP 明显下降。因此后续改为按真实锚点组织候选的来源感知融合，并在新配置中移除 RadarOccupancy。
5. 曾遇到 `GenIndicePairsBackward returned an incorrect number of gradients`、NaN 梯度和 FP32 OOM。当前 25 epoch 训练已能结束，日志中去噪器梯度为有限非零且 `missing 0/6`；AMP 偶有 skipped steps，需在复现实验中继续记录。多卡并不会汇总每卡显存，`--use_amp` 与四卡并不矛盾；`--batch_size` 在当前 DDP 命令中是总 batch。

## 4. 已完成的 VoD val 结果

以下均为各自 **epoch 25** 的日志值，单位为 AP/mAP 百分点。评测均是 `val` 1,296 帧。表中方法改动超过一个因素，**只能作为当前实验快照，不能当严格消融结论**。

| 运行 | Car | Pedestrian | Cyclist | 全区域 mAP | 行驶走廊 mAP | 日志 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| RHGM/HGSFusion 自复现 | 50.71 | 52.81 | 68.73 | **57.42** | **76.41** | [`vod_hgsfusion_4gpu`](../output/cfgs/hgsfusion/hgsfusion_vod/vod_hgsfusion_4gpu/train_20261002-220140.log) |
| 在线 Diffusion + 旧 DSM/SE 融合，SyncBN | 49.11 | 53.88 | 69.54 | **57.51** | **75.82** | [`online_diffusion_swinL_full_syncbn_4gpu`](../output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_full/online_diffusion_swinL_full_syncbn_4gpu/train_20261011-172922.log) |
| 在线 Diffusion + 普通局部注意力，旧 DSM | 48.70 | 46.84 | 68.15 | **54.56** | **74.35** | [`online_diffusion_local_attention_swinL_fixed`](../output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_full_local_attention/online_diffusion_local_attention_swinL_fixed/train_20261013-152619.log) |
| 在线 Diffusion + 来源感知锚点融合，移除 DSM | 47.38 | 54.13 | 69.35 | **56.95** | **75.31** | [`source_fusion_swinL_full`](../output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_source_fusion/source_fusion_swinL_full/train_20261014-172421.log) |

最新来源感知运行的**最佳全区域 mAP** 在 epoch 19：**58.02**（Car 46.71、Pedestrian 53.29、Cyclist 74.05），对应行驶走廊 mAP **75.72**。到 epoch 25 全区域降为 **56.95**。这不是稳定的单调提升；不能只摘取 epoch 19 与其他实验的 epoch 25 宣称获益。基线目录虽然叫 `4gpu`，其日志明确写实际总 batch **5**；三个 SyncBN 改进运行总 batch **4**，所以当前横向比较仍受 batch/训练条件差异影响。没有多随机种子或显著性分析。

## 5. 现在的主要卡点

1. **检测收益不稳。** 最新模块在最佳轮次超过自复现全区域 mAP 约 0.60，但固定 epoch 25 低约 0.46，走廊 mAP 也低；Car AP 降、Pedestrian 小幅升。需要同设置、同轮次/预先指定选模规则和重复种子，确认这不是训练波动。
2. **来源感知融合与移除 DSM 同时发生。** 当前无法把变化单独归因于锚点注意力、图像独立路径、DSM 移除或优化随机性。普通局部注意力的失败也不能直接证明新注意力有价值。
3. **深度监督配对有噪声。** 当前像素最近邻 ≤2 px，细目标边界、前后景重叠、多深度回波会错配；同一 LiDAR 回波可被多个候选复用。相机 Z、雷达径向距离、LiDAR 欧氏距离不能混用。需要按类别、像素距离、深度跨度、边界和目标距离分组核查，必要时降低不可靠配对权重。
4. **扩散目标仍是代理残差。** `x0` 主要来自冻结基础预测器，历史诊断中一维扩散与基础残差相关系数约 **0.978**；仅有可训练梯度或更多生成点，不能证明扩散学到了更好的几何分布。
5. **图像条件不可靠。** Swin-L 仍会漏掉密集遮挡自行车、在曝光/反射区域产生错误区域；当前 `soft_score` 未校准。真实雷达锚点不被 mask 硬裁掉，是已实现的基本防护，但输出质量仍要逐场景测量。
6. **实验归档不足。** 代码未提交；尚缺严格同预算消融、多种子统计、完整在线延时/显存及最终模型的同候选 LiDAR 深度诊断。旧诊断子集的误差不能直接代表完整检测模型。

## 6. 建议的下一步，按优先级

1. **冻结可比较实验信息。** 保存每个运行的实际 GPU 数、总/每卡 batch、SyncBN、AMP、数据增强、Mask2Former 文件版本、随机种子、checkpoint epoch 与哈希。先确认基线的总 batch 5 是否需要按总 batch 4 重跑，或通过严格控制设置另建对照。不要用目录名推断实际卡数。
2. **先做现有 checkpoint 的误差剖析。** 在同一 1,296 帧验证集、同一帧列表和同一 IoU/后处理口径下，比较 epoch 25 及事先定义的最佳 checkpoint；输出 Car/Pedestrian/Cyclist 的逐帧与距离分组 AP、漏检/误检示例、真实/生成点数量、生成点到 LiDAR 的同规则深度误差。重点看小行人、01487 自行车、曝光和镜面区域。
3. **补最小控制消融。** 固定扩散候选和训练预算，分别测旧融合、移除 DSM 但不用锚点注意力、来源感知锚点注意力；必要时加仅真实雷达点对照。确保源点数、虚拟点预算和采样步数一致。再用多个种子估计波动，不能只比单次最佳 epoch。
4. **再决定是否修改模型。** 若改善主要来自可靠候选，优先修 LiDAR 配对/监督权重与生成点置信度；若融合仍无稳定增益，检查真实点和生成点特征在注意力中的实际权重与 BEV 覆盖。不要先增加生成点数量或堆更大注意力网络。
5. **整理代码状态。** 审阅并分批提交在线生成、相机 BEV 投影、来源感知融合和配置；保护已有 checkpoint/日志/数据，不用 `git add .`。训练和评测命令只在用户明确要求执行时运行。

## 7. 对话中反复出现、应避免的坑

- **把不同候选/锚点/配对规则的点直接比较 MAE。** 必须固定来源索引、候选像素、LiDAR 目标及相机 Z 定义；2D 像素近邻不保证同一物体表面。
- **把点多、图上聚集或深度 MAE 低等同于 AP 涨点。** 应同时检查生成点几何、误检、BEV 覆盖和完整检测 AP。3D 检测框投影到图像后看起来是 2D 框，查看可视化须核对 GT/预测图例。
- **把 Mask2Former 导出的实例分数当校准概率或把分割前景当唯一候选来源。** 阈值 0.3 不能解决所有漏检；在相机失效区应保留雷达自己的候选与特征。
- **把 LiDAR 当成推理输入、干净雷达点云或绝对可靠的逐像素真值。** 当前只在训练时用于稀疏相机 Z 监督；边界与遮挡处要检查配对质量。不要让 RHGM 结果作为新模型的回退目标。
- **把代理残差扩散说成从真实致密雷达点学习的生成模型。** 当前 `x0` 来自冻结基础预测器，应该与确定性修正及随机扰动在同候选上比较。
- **忽略训练条件。** `--sync_bn` 对每卡 batch 1 的运行影响很大；旧无 SyncBN 扩散运行的全区域 mAP 仅约 50.69，不能据此判断扩散本身。四卡不等于四卡显存合并；去掉 `--use_amp` 会使用 FP32 并更易 OOM。AMP skipped steps 需结合非有限损失和梯度看，不宜单凭平滑 loss 判断正常。
- **训练还没完成就下最终结论，或挑各自最好 epoch 直接比。** 当前最新训练已完成，但应报告固定轮次、最佳轮次的选取规则及波动；验证集可用于选模，却不是独立的最终泛化证据。
- **未经确认就执行耗时或不可逆步骤。** 新会话先解释实验设计、命令和预期输出；用户明确要求后再启动训练、分割、重评测或提交代码。
