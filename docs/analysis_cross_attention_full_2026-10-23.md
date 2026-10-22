# 2026-10-23：cross-attention 全量训练与原始 HGSFusion 对照

本报告只做分析和离线核验，没有修改训练代码、没有启动新训练。

## 1. 本次运行与核验范围

- 运行：`output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_cross_attention/s1_surface_cross_attention_full_20261021-231420/`。
- 日志：`train_20261021-231454.log`。25 epochs 完成，2026-10-22 18:57 训练结束、23:49 评测结束。
- 训练5139帧，验证1296帧；4卡，总batch=4，每轮1285步，共32125次迭代。
- 逐轮检查25个 `result.pkl`：每轮1296个唯一frame_id，帧集合一致，score和boxes_lidar全部有限。
- run_manifest记录的25个源文件SHA256均与当前工作区一致。这支持把本次结果对应到当前实现；并不代表整个工作区与官方仓库相同。
- 完整读取2,509,891条TensorBoard事件；已记录标量没有非有限值。日志采样中的去噪器梯度有限，没有缺失张量。
- AMP共跳过9次更新，占32125次迭代的0.028%；成功更新32116次。跳步不等于训练完全没有过溢出，但频率不足以支持“数值崩溃导致本轮失败”的解释。
- 训练耗时19:42:23，上轮表面监督版约19:52:19。当前与上一轮耗时接近；不能用此前15小时与18小时的印象直接归因于本轮cross-attention。

完整原始分析输出：`output/test/1023/cross_attention_analysis/`。日志解析、预测完整性和事件读取脚本为 `analyze_completed.py`；几何检查为 `audit_geometry.py`。

## 2. 检测结果：有改善，但还没有超过复现基线与历史最好

以下采用本仓库日志输出的VoD AP11指标。EAA和Driving Corridor分别选最佳轮，因此同一行的两项最佳值可能来自不同checkpoint，不能拼成一个模型的性能。

| 实验 | 最佳EAA | 轮次 | 最佳Corridor | 轮次 | 第25轮EAA / Corridor | 20–25轮平均EAA / Corridor |
|---|---:|---:|---:|---:|---|---|
| RHGM本地复现 | 57.4157 | 25 | 76.5804 | 24 | 57.4157 / 76.4134 | 56.8739 / 75.4609 |
| 代理扩散＋来源融合 | 58.0198 | 19 | 75.8710 | 20 | 56.9550 / 75.3053 | 56.8928 / 75.2468 |
| S1＋Reader质量头 | 56.3215 | 15 | 78.1659 | 15 | 56.1189 / 76.2825 | 55.6433 / 75.5380 |
| S1＋局部三维表面监督 | 56.2968 | 19 | 77.3740 | 14 | 54.3687 / 74.1959 | 54.1083 / 74.3257 |
| 本次：再加扩散内图像cross-attention | **57.1970** | **22** | **77.4374** | **15** | **55.8513 / 76.1340** | **56.2757 / 76.2490** |

本次相对上一版：最佳EAA +0.9002，最佳Corridor +0.0634；后六轮平均EAA +2.1674、Corridor +1.9233。因此本轮既改善峰值，也改善后期平均表现。

但最佳EAA仍比RHGM复现低0.2188，比代理扩散历史最好低0.8229；比用户提供的官方58.96低1.7630。最佳Corridor比官方79.46低2.0226，也没有超过S1版78.1659。

本轮EAA峰值在22轮，不能再说修改网络后都在前15轮达到峰值。Corridor峰值确实仍在15轮。

### 类别分解

| checkpoint与区域 | Car | Pedestrian | Cyclist | mAP |
|---|---:|---:|---:|---:|
| 本轮e22，EAA | 49.2207 | 52.0403 | 70.3300 | 57.1970 |
| 本轮e25，EAA | 48.5133 | 48.9679 | 70.0728 | 55.8513 |
| 本轮e15，Corridor | 80.2541 | 64.0393 | 88.0187 | 77.4374 |
| 本轮e25，Corridor | 80.5927 | 59.5554 | 88.2539 | 76.1340 |
| RHGM复现e25，EAA | 50.7077 | 52.8120 | 68.7275 | 57.4157 |
| 用户提供官方，EAA | 51.67 | 52.64 | 72.58 | 58.96 |
| 用户提供官方，Corridor | 88.28 | 62.61 | 87.49 | 79.46 |

- 本轮e22对RHGM复现e25：Car -1.4870，Pedestrian -0.7717，Cyclist +1.6024。收益集中于Cyclist，尚未普遍覆盖三类。
- e22→e25，EAA回落1.3456，其中Pedestrian下降3.0724，是主要来源。
- e15→e25，Corridor中Car、Cyclist略升，Pedestrian下降4.4839。后期退化不是三类一起崩溃。
- 官方差距的区域分布不同：Corridor的Car约80对88.28，差距明显；不能只看三类平均值。

## 3. 几何确实改善，检测回落不能只解释为深度不准

重新运行32帧配对审计：五个checkpoint使用完全相同的候选UV与固定随机过程，取所有模型均有直接LiDAR参照的2378个点。生成与Reader推理完成后才加载LiDAR作评价，LiDAR没有作为推理输入。

生成器/Reader在CPU执行以匹配此前审计的随机过程，图像FFN在GPU FP32执行。该检查评估的是直接可关联点上的相机Z深度误差，不是全部生成点的三维真值误差，也不是正式检测AP评测。

| checkpoint | 深度MAE（m） | 误差≤0.5m比例 | Reader质量AUROC | Brier（低更好） |
|---|---:|---:|---:|---:|
| 上一版surface e19 | 0.5788 | 55.30% | 0.7082 | 0.2184 |
| 上一版surface e25 | 0.5635 | 56.31% | 0.7220 | 0.2114 |
| 本轮cross e15 | 0.5402 | 59.08% | 0.7003 | 0.2166 |
| 本轮cross e22 | **0.5087** | **62.15%** | 0.7086 | 0.2087 |
| 本轮cross e25 | **0.5064** | **62.53%** | 0.7107 | 0.2073 |

最佳检测轮之间MAE下降约12.1%；同为e25时下降约10.1%。但本轮e22→e25的几何MAE继续下降，EAA却下降。因此“几何改善能否被检测分支有效使用”已经成为独立问题。

Reader质量头有区分能力：本轮e22最低分四分位MAE约0.730m，最高分四分位约0.272m。但AUROC没有明显超过上一版；几何概率也不等于对检测有帮助的概率。Brier下降还受正确点比例变化影响，不能单独证明排序能力提高。

32帧结果不能代表全部生成点，更不能替代多随机种子结论。

### 监督覆盖与融合强度

以下是训练rank0完整事件的epoch均值，不与上述验证32帧统计混用。

| 指标 | e15 | e22 | e25 |
|---|---:|---:|---:|
| 每帧生成点 | 999.56 | 998.87 | 998.80 |
| 直接LiDAR关联点 | 71.35 | 72.08 | 72.42 |
| S1额外监督点 | 309.92 | 311.94 | 314.36 |
| 表面额外监督点 | 17.67 | 17.37 | 18.07 |
| 监督并集 | 398.94 | 401.39 | 404.85 |
| Reader质量Brier | 0.2094 | 0.2008 | 0.1993 |
| Pillar生成门控均值 | 0.2929 | 0.3225 | 0.3221 |
| Pillar生成更新 / 真实特征范数 | 0.1627 | 0.1854 | 0.1816 |
| 纯生成Pillar数 | 685.03 | 683.37 | 680.42 |
| 扩散内图像attention gain | 0.2397 | 0.3196 | 0.3275 |
| 后端来源attention gain | 0.0198 | 0.0207 | 0.0205 |
| 后端稀疏残差 / 基础融合范数 | 0.000698 | 0.001416 | 0.001334 |

监督并集约40.5%，直接监督仍约7.25%。本轮增加cross-attention没有扩大标签关联规则；表面额外覆盖仍仅约18点，尚未解决剩余约六成生成点缺少当前监督的问题。

扩散内attention和后端attention是两处不同模块：前者已学到非零图像残差增益；后者残差整体幅度约为基础融合的0.13%，改动幅度很小。范数比不是因果贡献率，需消融验证，也不能据此说其梯度为零。

Reader的生成分支更新比例约18%，数百个纯生成Pillar也实际进入稀疏骨干。不存在“当前生成点根本没进PillarNet”的旧问题；但低权重不等于从稀疏坐标集合中移除该Pillar。

## 4. 当前代码与原始HGSFusion的完整结构差异

对照官方论文[DSM说明](https://arxiv.org/html/2412.11489v1)、[官方VoD配置](https://raw.githubusercontent.com/garfield-cpp/HGSFusion/main/tools/cfgs/hgsfusion/hgsfusion_vod.yaml)、本地保留的原Reader和复现运行保存配置。下面区分累积改动与本轮新增改动。

### 4.1 致密化：RHGM固定几何 → 在线一维深度扩散

原版RHGM离线在图像前景中做Gaussian/uniform采样，由邻近前景雷达点提供深度、属性。当前由最多256个真实雷达锚点各产生4个候选，软前景约束排序，沿候选固定相机射线学习深度残差；训练4步、评测8步DDIM。

当前x0监督是LiDAR深度残差，直接/S1/局部三维表面提供不同可信度的训练标签，SmoothL1 beta=0.5，另有雷达距离可达范围约束。LiDAR只用于训练监督。

**表面监督不等于沿表面扩散。** 当前局部三维平面拟合后，仍与固定候选射线求交获得深度标签；没有把切平面二维移动的pilot接入本次全量训练。

输入点预算也不同：此前同32帧同ROI/FOV统计，原离线流程平均保留约3712个生成点，当前约1000个；原版还有约258个带语义的前景真实点副本。该统计不是全验证集平均，但足以说明两者密度和语义证据没有严格对齐。

代码：`pcdet/models/backbones_3d/vfe/online_radar_diffusion.py`、`diffusion_online/geometry.py`、`diffusion_online/lidar_teacher.py`、`diffusion_online/surface_teacher.py`。

### 4.2 原版前景真实点语义路径没有完整保留

原版数据包含raw真实点(1,1)、前景真实点语义副本(0,0)、生成点(0,1)。这里的“前景”来自图像预测mask，并不是用3D GT框筛点；部分旧代码注释和变量名容易误导。

原版split编码把raw属性放在一组通道，把前景真实点/生成点的属性与语义放在另一组通道，并保留类型标志；随后共用一个PillarMaxPooling的MLP、BN与max pool。它并不是为前景和生成点分别建立两套独立MLP。

当前online数据入口只建立raw真实点，再由生成器追加虚拟点，不再载入前景语义真实点副本。当前真实点Reader输入10维：XYZ、四个物理属性、pillar中心偏移；没有原版前景点的八维图像语义。图像依然通过扩散attention和后端融合参与，但这两处不能直接视为原版点级前景语义路径已恢复。

代码：`pcdet/datasets/kitti/vod_dataset.py:542`、`pcdet/models/backbones_3d/vfe/pillarnet_modules/dynamic_pillar_encoder.py:64`、`source_aware_pillar_encoder.py:196`。

### 4.3 Reader：通道分槽＋共享编码 → 分别编码、分别聚合、同pillar门控融合

当前真实点10维与生成点29维分别编码，使用LayerNorm；真实点max pool，生成点按质量、几何先验、来源数量加权聚合，再与真实分支做残差门控融合。

Reader质量头接受独立几何标签BCE；质量分数作为聚合权重时detach，所以它是几何可靠性的辅助预测，不是由检测损失直接训练出来的任务贡献分数。Pillar门控本身仍主要由检测目标训练，不应把门控均值解释为几何正确率。

配置 `REAL_POINTS_ONLY=False`，生成Pillar已进入原稀疏骨干，纯生成Pillar也参与后续卷积。

### 4.4 原DSM的空间同步与占据监督目前未启用

官方配置含 `RadarOccupancy2DV2`、ASPP和 `USE_OCC_LOSS=True`：从雷达BEV预测空间占据模式，用GT框派生的占据标签与focal loss训练，再对图像BEV进行空间调制。

当前配置没有 `RadarOccupancy`，`FusionVFE.use_radar_occupancy=False`。替代的 `ImageBEVProjector`完成图像体积的高度/通道压缩，但没有原占据预测及其监督。后端真实点presence mask和融合gate不是这个GT监督的空间同步模块。

因此当前改变的不仅是点生成器，还移除了原模型的一条检测相关监督与融合路径。其损失消失也意味着原版和当前的总训练loss不能直接按绝对数值比较。

代码：`fusion_vfe.py:82`、`image_bev_projector.py`、`radar_occupancy_2d_v2.py`、`pcdet/models/detectors/caddn.py:92`。

### 4.5 原DSM的模态同步SE也被替换

原版 `FusionAfterBEVSEDirect`将图像/雷达BEV拼接，经卷积、BN、ReLU和全局SE通道调制融合。

当前 `FusionAfterBEVAnchorGroups`有稠密image/radar路径与门控，并以真实来源token和最多4个生成token做来源分组attention，再把稀疏更新回写BEV。保留的radar路径已经过真实与生成混合Pillar的骨干，不能理解成完全独立、未受生成点影响的纯真实点检测分支。

代码：`pcdet/models/fusion/fusion_after_bev_se_direct.py`、`fusion_after_bev_anchor_groups.py`。

### 4.6 虚拟点物理属性解释发生变化

原RHGM直接继承邻近前景雷达点的RCS、Doppler、time。当前 `source_context`显式区分来源测量与候选点先验，仅在当前时刻、小角度等条件满足时使用投影Doppler及其低置信度，不能视为完整三维速度真值；没有从LiDAR强度制造新RCS。多帧动态目标也没有因此自动获得运动补偿。

### 4.7 本轮相对上一版真正新增的是扩散内局部图像cross-attention

- Q：雷达条件、当前扩散状态和时间步编码。
- K/V：共享图像FFN四个尺度的局部3×3特征，总36个token；64维、4头。
- K/V在一帧内缓存复用；图像FFN提前执行一次，完成生成后再F2V。
- 新增39426个去噪器参数，去噪器总计48003参数；原基础MLP为8577参数。
- 图像残差gain从0.1初始化，最终约0.328；不是注意力正确率。
- 旧patch条件CNN冻结且不再执行；基础条件编码继续训练。
- ResNet101图像主干权重仍冻结，但channel_reduce可以接收新增几何目标的梯度，图像与生成分支的优化耦合发生变化。
- 修复优化器参数遍历，确保父模块直接持有的 `level_embedding`、`image_gain`真正进入优化器。

这不是LiDAR作为K/V，不是LiDAR蒸馏，也没有把固定射线替换为沿平面生成。新增文件 `diffusion_online/image_cross_attention.py`。

### 4.8 大模块中哪些没有替换

对照复现保存配置，以下主配置一致：ResNet101四尺度图像FFN、F2V、`SpMiddlePillarEncoder18`稀疏骨干、`FPN_LSS`雷达neck、`AnchorHeadSingle`检测头及anchors/target assignment/box/cls/dir/NMS配置。ROI和0.16m pillar尺度一致。

所以应精确表述为：**点输入和Reader改变了，同一骨干接收到的稀疏坐标与特征也改变了；稀疏骨干主体和检测头没有换成新架构。** Swin-L是外部Mask2Former语义缓存来源，不是当前检测器的图像主干。

训练工程还累积了AMP GradScaler跨epoch保留/断点恢复、参数覆盖检查等修复。当前使用固定随机种子、4卡batch4；早期复现日志的启动batch/world-size记录与每轮步数存在不一致，且未固定种子，不能当作严格控制变量对照。

## 5. 目前更合理的判断与下一步顺序

1. **保留cross-attention作为有效候选。** 本轮检测峰值、后期均值、配对深度均比上一版改善，已有正面证据；单次运行不足以证明收益完全由attention本身带来，因为新参数初始化、视觉条件和梯度路径也发生变化。
2. **先核对原版能力的保留，再堆新扩散复杂度。** 优先做当前版＋原DSM占据空间同步/原SE融合的单因素消融，分别恢复，不能一次把两者都改掉。占据监督对目标存在性直接提供训练信号，值得优先测试；恢复不保证涨点。
3. **再检验前景真实雷达点的图像语义。** 保留软前景，把语义附加到真实测量分支，保留点类型；不要直接把原版(0,0)前景副本塞给现有Reader，它目前按第一标志区分真/生成，会造成路由与生成元数据不匹配。这个试验应保持生成点数不变。
4. **针对Pedestrian做检测诊断。** 对比e15/e22/e25按距离、真实点数、附近纯生成Pillar数分桶的召回、定位误差和假阳性，再做纯生成Pillar抑制与后端稀疏残差置零消融。这样才能区分几何污染、分类/排序退化和融合贡献，不能仅凭loss下降推断具体原因。
5. **建立同预算、同种子的RHGM对照。** 固定4卡、初始化、mask缓存和点预算，并保留原编码与DSM。当前比较混合了生成器、点数、点语义、Reader、融合和辅助loss六类因素，不能将差值简单写成“diffusion不如几何方法”。

研究方向可以继续聚焦“几何监督下的状态条件局部图像attention”，但论文性能归因首先需要以上控制变量；当前证据更支持改善几何及部分检测，而不支持它已全面优于原HGSFusion。

## 6. 可复查文件

- 本次所有轮检测值：`output/test/1023/cross_attention_analysis/detection_results.json`
- 预测与源码核验：`output/test/1023/cross_attention_analysis/completion_audit.json`
- 完整事件统计：`output/test/1023/cross_attention_analysis/tensorboard_epoch_stats.json`
- 32帧配对几何：`output/test/1023/cross_attention_analysis/geometry_val32.json`
- 点级配对数组：`output/test/1023/cross_attention_analysis/geometry_queries.npz`
- 完整后期曲线：`output/test/1023/cross_attention_analysis/completed_detection_trends.png`
