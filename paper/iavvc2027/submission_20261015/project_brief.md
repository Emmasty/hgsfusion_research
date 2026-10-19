# 项目介绍与 IAVVC 2027 摘要建议

版本：2026-10-15，北京时间。研究阶段稿，作者信息待补。

## 推荐题目

**Radar-Anchored Depth Diffusion for Source-Aware Radar–Camera 3D Object Detection**

中文：**面向雷达—相机三维目标检测的雷达锚定深度扩散与来源感知融合**。

题目覆盖已实现的技术主线，不提前承诺性能、实时性或全天候鲁棒性，也不将“使用扩散”本身作为创新结论。暂不另造方法缩写，后续可以根据最终有效模块调整。

备选一（突出融合）：**Source-Aware Fusion of Measured Radar Returns and Diffusion-Generated Geometry for 3D Object Detection**。

备选二（突出几何）：**Geometry-Constrained Depth Diffusion for Radar–Camera 3D Object Detection**。

## 项目介绍

本项目基于 HGSFusion/OpenPCDet 开展4D雷达与相机三维目标检测研究，当前主线是将真实雷达回波附近的几何补全与来源感知融合结合起来。已有 HGSFusion 使用 RHGM 生成混合点，并通过 DSM 协调雷达与图像特征；本项目探索在检测器前向过程中在线生成局部几何候选，随后利用实测回波与候选之间的来源关系控制候选信息的注入。研究目标是让补全出的几何对检测产生可重复的收益，而不以点云更稠密或可视化更完整作为成功标准。[HGSFusion 原论文](https://arxiv.org/abs/2412.11489)

当前实现以真实回波为锚点，在距离、方位角、俯仰角上扰动生成候选，再通过条件一维扩散沿候选的相机射线修正相机Z深度。与直接预测三维偏移相比，该参数化保持既定候选的图像投影；最新配置还同时限制相对初始候选的三维位移和相对来源锚点的雷达距离差。图像块、分割支持、雷达邻域和属性用于提供条件。分割不是唯一准入条件：无掩码支持的有效雷达来源仍有机会产生候选。

最新实现使用训练期稀疏LiDAR深度残差作为扩散目标，并剔除部分歧义及不可行配对；推理不读取LiDAR深度。雷达PillarNet仅编码真实点，生成候选在独立的来源分组路径中融合。锚点作为query聚合自身候选，并保留实测回波选项；按组大小归一化和双线性BEV散射，使候选的位置、来源及权重共同影响其贡献。真实雷达路径独立保留，相机BEV提供带门控的稠密信息。

这些机制是已实现的方法设计，是否带来检测收益仍需验证。最新几何约束版本尚未正式训练；已完成全量训练的是旧代理残差版本，不能将其AP写成最新模型的性能。

## 三个候选贡献及证据边界

1. **雷达锚定的受约束深度生成。** 扩散只预测相机Z残差，输出沿相机射线变化，并受位移与雷达距离约束。球坐标高斯扰动是可调先验，2 m距离容许量也不是校准后的雷达误差标准差。
2. **利用来源关系的候选融合。** 通过真实锚点组织候选，分别编码测量与假设，以保留真实选项的注意力控制候选贡献。原HGSFusion已有真实/虚拟点标志和分离特征槽，不能将“首次区分真实/虚拟点”写成贡献。当前候选权重也不是校准后的概率。
3. **检测与几何的联合优化及验证。** 代码将检测损失、噪声预测损失和采样深度损失组合；连续采样与双线性散射提供梯度路径。CPU检查支持局部链路可运行，尚不等于完整CUDA检测器训练已验证，更不能直接写“全面可微”或“端到端实时”。

## 最新方案的技术定义

- 配置：`tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_lidar_geometry.yaml`。
- 每帧最多256个真实锚点；每来源先提出8个候选、最多保留4个，越界过滤后可减少。训练/评测采样步数为4/8。
- `x0 = (z_LiDAR - z_prior) / 2 m`；仅有效训练配对参与加噪和噪声监督。冻结基础网络仍提供条件和初始化，但它的预测不再充当新配置的x0。
- 相机Z残差与雷达径向距离分别计算；相对初始候选的三维位移上限3 m，相对来源距离容许量2 m。
- LiDAR配对半径2 px；局部深度跨度大于2 m时拒绝监督。按像素距离加权，同一LiDAR像素复用时除以复用数量。像素邻近仍不能保证属于同一物体表面。
- 当前总损失：`L_det + 0.1 L_noise + 0.1 L_depth`。检测梯度的实际贡献及约束裁剪造成的梯度饱和仍需正式训练诊断。
- Mask2Former Swin-L分割图目前预计算；“在线”仅指候选点在检测器forward内生成，不能据此宣称整条感知链已实时在线运行。
- RCS作为来源上下文；生成点RCS置零占位。仅对当前扫描、小角度变化候选提供低可信度最小范数Doppler估计；历史扫描不可估计时为零占位。这不是完整速度恢复或动态目标运动补偿。

## 已有实验：旧模型快照

以下数字重新从对应原始日志提取；均为VoD val 1,296帧、第25轮，单位为AP百分点。**这些不是最新LiDAR残差几何版本的结果，也不是严格控制消融。**

| 旧实验 | Car | Pedestrian | Cyclist | 全区域mAP | 走廊mAP |
|---|---:|---:|---:|---:|---:|
| HGSFusion/RHGM自复现 | 50.71 | 52.81 | 68.73 | 57.42 | 76.41 |
| 在线代理扩散＋DSM/SE | 49.11 | 53.88 | 69.54 | 57.51 | 75.82 |
| 在线代理扩散＋局部注意力，保留DSM | 48.70 | 46.84 | 68.15 | 54.56 | 74.35 |
| 在线代理扩散＋旧来源融合，移除DSM | 47.38 | 54.13 | 69.35 | 56.95 | 75.31 |

旧来源融合最佳全区域mAP为58.02（epoch 19），但epoch 25为56.95。不能挑选epoch 19与基线epoch 25比较后声称稳定改善；基线实际总batch为5，其余三项为4。融合结构、DSM、候选生成与训练条件亦存在共同变化，尚缺多种子重复。

独立的早期几何诊断使用官方train中的4个留出帧（02466、03860、07496、08901），不是官方val。固定5,653条候选—LiDAR配对，深度MAE分别为：原始候选9.07 m、确定性修正8.49 m、确定性修正加噪8.52 m、一维代理扩散8.56 m。旧三维扩散投影漂移中位数54.06 px，一维版本的最大漂移约0.000089 px。结果支持沿射线参数化的投影保持性质，未证明扩散优于确定性修正。

本次实际运行`test_online_lidar_geometry.py`，10项CPU检查通过，覆盖射线、距离/位移约束、LiDAR配对权重、无分割候选、推理不读LiDAR、新x0定义、联合反向、散射坐标梯度及重复候选数值不变性。没有启动训练、分割或大规模评测。

## 全文前优先补齐的实验

1. **统一对照条件。** 固定VoD划分、batch、SyncBN、AMP、分割缓存、点数/采样预算与选模规则；保存代码和权重哈希。先用单种子筛选，再对基线、确定性最佳对照和完整方法进行至少3个相同种子的重复。
2. **回答扩散是否必要。** 同候选、同配对、同融合比较雷达先验/高斯补点、确定性深度修正、确定性修正加噪和直接LiDAR残差扩散。报告全部候选覆盖率、监督拒绝率、深度误差及检测AP，避免仅统计容易匹配的幸存候选。
3. **拆分融合收益。** 固定生成器，依次比较真实雷达＋相机、候选普通注入、来源分组注意力；分别检查保留真实路径、候选组归一化和双线性散射。DSM开关需独立控制。
4. **验证失败场景。** 按类别、距离、雷达支持点数、分割漏检/误检分组；优先分析密集遮挡自行车、曝光/反射区域和Car AP下降。自然失败案例与人为退化测试分别报告。
5. **报告开销。** 分列Mask2Former、候选生成、检测器的时延及显存，再计算完整链耗时。若TJ4D监督或迁移协议尚未确定，摘要不承诺该数据集结果。

目前最重要的论文判断是：直接监督的扩散，能否在统一预算下优于确定性修正；来源分组融合，能否在保留真实雷达路径的同时稳定利用生成几何。若扩散无额外收益，应据实缩减方法和标题。

## 与相关工作的定位

HGSFusion已研究语义辅助混合生成与双同步，因此这里应突出具体的新生成变量、监督目标与来源分组机制，而非把原框架重新命名。[原论文](https://arxiv.org/abs/2412.11489)

雷达扩散及重建已有先行工作。WACV 2024的《A Robust Diffusion Modeling Framework for Radar Camera 3D Object Detection》涉及雷达—相机扩散；2026年的《Dual-View Radar Reconstruction》涉及扩散重建及原始/伪点云融合；HyperDet也涉及训练期LiDAR指导的前景几何增强。仅凭“扩散＋融合”不足以确立新颖性。当前组合的价值仍需更完整文献对比和受控实验支持，本文不声称“首次”。[WACV论文](https://openaccess.thecvf.com/content/WACV2024/papers/Wu_A_Robust_Diffusion_Modeling_Framework_for_Radar_Camera_3D_Object_WACV_2024_paper.pdf)、[Dual-View论文](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ell2.70568)、[HyperDet当前版本](https://arxiv.org/abs/2602.11554)

## 代码与数据来源

| 环节 | 核对文件 |
|---|---|
| 数据、训练期LiDAR隔离 | `pcdet/datasets/kitti/vod_dataset.py` |
| 在线候选与残差监督 | `pcdet/models/backbones_3d/vfe/online_radar_diffusion.py` |
| 射线、距离区间、匹配权重、属性估计 | `diffusion_online/geometry.py` |
| 来源注意力与BEV散射 | `pcdet/models/fusion/fusion_after_bev_anchor_groups.py` |
| 真实雷达主干与相机BEV | `pcdet/models/backbones_3d/vfe/pillarnet.py`、`image_bev_projector.py` |
| 模块接入与总损失 | `pcdet/models/backbones_3d/vfe/fusion_vfe.py`、`pcdet/models/detectors/caddn.py` |
| 条件编码与去噪器 | `diffusion_test/radar_prior_model.py`、`diffusion_debug01/oned_model.py` |
| 图像分割缓存 | `diffusion_online/prepare_masks.py` |
| 诊断与实现检查 | `diffusion_debug01/summary.json`、`tests/test_online_lidar_geometry.py` |

`evidence.json`记录335个Python源文件的静态结构与哈希、4次运行的日志路径/哈希/逐轮指标及本次检查结果。静态清单不等于逐行审计全部上游代码；本次语义核对重点覆盖实际检测路径与研究增量。原有摘要文件和模型代码均未修改。

## 投稿格式与时间

2026-10-15查询官网：摘要200–500词、IEEE格式、双栏10 pt、US Letter、最多1页。摘要截止日2026-10-15，全文截止日2026-12-01；具体关门时间和时区以EDAS为准，不直接将12月2日作为已核实截止日。[作者说明](https://iavvc.org/2027/authors/initial-author-instructions)、[会议日期](https://iavvc.org/2027/)

本目录提供独立英文摘要PDF和IEEEtran LaTeX源稿。当前环境没有TeX，PDF采用可嵌入字体的本地双栏排版；它是供审阅的摘要版式稿，尚未经官方模板编译或EDAS检查。作者顺序、单位和邮箱需在上传前补齐。这里不代为投稿。

## 英文摘要

Sparse 4D radar returns and imperfect image semantics make radar–camera 3D object detection challenging for automated vehicles. Densifying radar inputs introduces geometric hypotheses whose reliability differs from that of measured echoes, requiring generation and fusion to account for their provenance. We present a radar-anchored depth diffusion framework with source-aware fusion. Measured radar returns seed local candidates through spherical-coordinate perturbations. A conditional one-dimensional denoiser refines camera-frame depth along each candidate ray using radar attributes, local radar geometry, image patches, and segmentation support. Refinement is bounded by candidate displacement and range consistency with the source return. Segmentation provides soft guidance, while a radar-selected candidate slot is retained independently of image support. During training, sparse projected LiDAR depths supervise residual denoising and sampled depth predictions; ambiguous local depth matches are excluded and repeated matches are downweighted. LiDAR is not required at inference. The radar backbone processes measured points only, while generated candidates enter a separate aggregation path. Source-conditioned attention groups each candidate with its measured anchor, retains the measured return as an attention option, and normalizes candidate contributions by group size. Candidate updates are bilinearly scattered into bird’s-eye view and combined with an independent radar path and gated dense camera features. Original radar cross-section and Doppler measurements remain source context rather than being assigned as newly observed candidate attributes. Preliminary diagnostics on four held-out frames from the training split show that ray-aligned refinement preserves candidate image projections within 0.001 pixels, but the earlier proxy-target diffusion does not outperform deterministic correction in matched depth error. Earlier full-split detection experiments likewise show no consistent gain from densification alone. These observations motivate the revised directly supervised, source-aware design. CPU checks verify its geometric constraints, inference independence from LiDAR, and generator–fusion gradient connectivity; controlled detection evaluation of the revised model remains ongoing.

## 中文摘要

面向自动驾驶车辆的雷达—相机三维目标检测，受到4D雷达回波稀疏及图像语义不完善的共同制约。雷达增密引入的几何假设与真实回波具有不同的可靠性，因此需要在生成与融合过程中显式考虑其来源。本文提出一种结合来源感知融合的雷达锚定深度扩散框架。首先，以实测雷达回波为锚点，通过球坐标扰动构造局部候选；条件一维去噪器结合雷达属性、局部几何、图像块及分割支持，沿候选相机射线修正深度，并以候选位移和来源距离一致性约束修正范围。分割提供软引导，同时保留不依赖图像支持的雷达候选槽。训练阶段采用稀疏投影LiDAR深度监督残差去噪与采样深度，排除局部深度歧义配对，并降低重复配对的权重；推理阶段无需LiDAR。雷达主干仅处理实测点，生成候选经独立聚合路径参与融合。来源条件注意力将候选与对应实测锚点组成局部组，保留真实回波选项，并按候选组大小归一化贡献；候选更新通过双线性散射写入鸟瞰视图，与独立雷达路径及门控稠密相机特征结合。原始RCS与多普勒测量保留为来源上下文，而非作为候选位置的新测量。官方训练集内4个留出帧的初步诊断表明，沿射线修正可将候选投影漂移控制在0.001像素内，但早期代理目标扩散的配对深度误差未优于确定性修正；早期全量检测实验也未显示单纯增密带来的稳定收益。这些观察促成了直接监督与来源感知的新设计。CPU检查验证了新设计的几何约束、推理不依赖LiDAR及生成器—融合梯度连通性，修订模型的受控检测评估仍在进行。
