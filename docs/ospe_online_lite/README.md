# OSPE-Online-Lite 设计与验证记录

当前优先训练 **E0-Mask**。默认配置 hgsfusion_vod_ospe_online_lite.yaml 在训练和推理时均读取 training/mask2former_swinL_t03 的 Swin-L 分割缓存。实测点仍由在线 OSPE 编码，不加载 RHGM 点副本。下文 E0 指原始无 Mask 对照，已保存在 hgsfusion_vod_ospe_online_lite_no_mask.yaml。两者尚无完整训练 AP。

## E0-Mask 生成路径

- 全局选择最多 256 个源，不强制分配前景配额。每源 8 条候选射线按 diffusion_online/geometry.py 的 select_image_supported_rays 保留 4 条。第一条保留雷达先验，其余按先验顺序、Mask 分数、源类别一致性及图像亮度质量排序，图像权重为 0.25。视野过滤前最多 1024 条进入后续流程。
- online_radar_diffusion.py 中 _radar_condition 清零两个外观槽。Mask 通过候选排序和生成点最终投影发挥作用。最终按原图坐标重新读取类别和置信度，Reader 对生成点使用 8 维 one-hot 乘置信度并保留分数。无 Mask 命中的有效点仍能保留。实测点不使用离线掩码语义，PRESERVE_RAW_MAX 默认关闭。
- 本地按 ImageSets 验证训练 5139 帧和验证 1296 帧的文件均存在。随机初始化检测器、预训练图像主干在验证帧 00168 上从 2048 条射线保留 1024 条。同一批候选将图像权重置零时，11 个源的选择发生变化。最终生成 1009 点，230 点有正 Mask 分数。GPU 单批 AMP 反向通过。这些结果仅验证路径，不能推断 AP 或表面覆盖率。
- 后续若要隔离排序作用，在 E0-Mask 上仅覆盖 MODEL.FusionVFE.OnlineDiffusion.RAY_IMAGE_WEIGHT 为 0.0，保留 8 条候选和最终 Mask 编码。直接对比无 Mask E0 还会改变候选采样与随机数流。

## 证据与可复核范围

[逐轮结果](epochs.csv)记录训练日志里的完整验证，排除 smoke。[最佳和末轮权重](checkpoints.csv)的 role 分别按 EAA、ROI 和最后已评估轮选择，同一行两区域来自同一 checkpoint。逐个读取了这些权重的 epoch 和 model_state，核对了相应 result.pkl 中的 1,296 帧。表中 trainable 是日志字段，缺项用短横线，不能当作总参数。运行仍在继续时表格只反映审计截面。只有 checkpoint 没有完整验证的更晚轮次不参与排名。

- Lite 为 research/lite_compute_dsm_improve 的 f8ea91e，state_consistency_dsm_full_20261110-185206。对应配置 hgsfusion_vod_consistency_dsm.yaml 应从该提交或运行目录取。工作树同名文件已变化。历史 Lite 为四卡全局 batch 4。
- 11 月 25 日 direct 对应 research/OSPE 的 7f90d3f。11 月 26 日 split 的清单 Python 文件与 cc40e68 匹配。research/OSPE_IMPROVE 和 research/OSPE_LITE_DSM_DIFF 目前是同一提交，不能按两个独立实验计。两次使用 hgsfusion_vod_ospe.yaml，命令覆盖 SWEEP_MODE=all。双卡、全局微批 2、累积 2。OSPE direct 是已有的概率槽实现，配置有 learned 映射，未找到可独立核验的 Embed、Count 训练结果。
- 11 月 29 日同前缀运行按自身 effective_config.yaml 和源码快照报告。它关闭质量头、使用 geometry_only，将背景监督延长到 51.2 m 并改变远区权重，日志只有 3,385,558 个可训练参数，不能视作单独删质量头。12 月两次 dual_amax 使用不同训练步数及 batch，详见逐轮表和各自日志。research/OSPE_SHARED_ENCODER 为 d0b5b9c，research/Dual_amax_OSPE 为 cae46aa，不将无源码哈希对应的历史分数挂到分支名下。
- research/OSPE_Soft_mask 为 8c523ed，soft_mask_1210 的 hgsfusion_vod_online_mask_semantic.yaml 与日志打开 75% 掩码配额、阈值 0.3、网格去重 0、软分数和 DUAL_AMAX。另有 online_mask_sem_mode1_soft_2gpu_acc2 与后续 Lite D，不能互借分数。Soft Mask 为双卡微批 2、累积 2。固定随机种子开关见表，主要训练脚本为 666 + LOCAL_RANK、数据加载 666，扩散验证候选为 42 + 帧号。没有多种子置信区间。
- 主要实验采用 VoD 五帧雷达、5,139 训练帧、1,296 验证帧，官方仓库 pcdet/utils/vod_utils.py 的 3D AP11，Car/Ped/Cyc IoU 0.50/0.25/0.25。ROI 用相机中心 |x|≤4 m、z≤25 m，GT 高度大于 40 像素并执行类别、遮挡及忽略规则。AP11 取 41 格精度曲线的 0,4,…,40，和 R40 不同。

## 差距的来源

| 运行 | 轮次 | EAA Car/Ped/Cyc | EAA | ROI Car/Ped/Cyc | ROI |
|---|---:|---|---:|---|---:|
| Lite |21|49.97 / 54.39 / 76.40|60.2570|87.15 / 64.59 / 95.24|82.3232|
| Lite 关闭 RHGM |21|48.53 / 53.74 / 70.70|57.6561|79.64 / 63.60 / 88.40|77.2117|
| OSPE 共享 direct |25|48.83 / 55.83 / 70.90|58.5210|79.13 / 66.01 / 88.65|77.9264|
| OSPE split |19|50.68 / 56.38 / 74.84|60.6352|80.76 / 66.77 / 94.74|80.7553|
| OSPE split |22|50.03 / 56.68 / 75.57|60.7617|80.56 / 66.44 / 87.38|78.1284|
| Soft Mask |16|49.38 / 53.97 / 69.69|57.6830|80.34 / 65.69 / 87.63|77.8847|

Lite→split19 的 EAA 三类差为 +0.71、+1.99、−1.56，ROI 为 −6.39、+2.19、−0.50。Car ROI 最大曲线召回从 0.8862 到 0.8523，非零精度格从 37 到 35，损失第 36 格的 AP11 采样。对应 Car ROI AP40 从 86.90 降至 83.26，仍存在差距。split22 的 Cyclist ROI 非零格从 split19 的 41 变成 40，AP11 最末格敏感。禁止只挑 EAA 最高轮。

[区域匹配](groups.csv)、[深度](groupsdepth.csv)、[遮挡](groupsocc.csv)、[交叉](groupsoccdepth.csv)为保存预测的固定阈值匹配数，N 是分母。使用 tools/research/audit_car_saved_predictions.py 的 match 和仓库 clean_data，分数≥0.10，遵循忽略规则。True 在 ROI 内按 ROI 匹配，False 是 EAA 匹配后只看 ROI 外 GT。分组是命中数，不等于 AP。列名 split19/22 为 11 月 26 日、shared25 为 11 月 25 日、nov29_15 为 11 月 29 日、mask16 为 12 月 10 日。s8 两列都执行 0.10 匹配。深度以相机 z 计算。

- ROI 外 Car 命中 1383→1447，其中 z>40 m 为 360→430。Ped 1037→1111，Cyc 587→564。ROI 内 Car 841→808，Ped 1212→1258，Cyc 578→574。EAA 还受置信排序和 FP 影响。
- ROI Car 遮挡 0/1/2 命中分别为 180→188、613→571、48→49。遮挡 1 且 10–20 m 为 279→261，20–25 m 为 175→151。ROI Car 固定阈值 FP 从 437 降至 313。较少报出部分真车与更少 FP 同时发生，不能只归因于语义分类。
- 历史 11 月 26 日 e19 另有 eval/epoch_19/val/steps8_score003，日志 1030/1030 加载，原阈值 0.03 的 EAA/ROI 为 59.6545/80.1545。将保存预测按 ≥0.10 截断复评得 60.5055/78.4973，三类 ROI 为 80.50/66.58/88.42。4 步原评为 60.6352/80.7553。降序无类别 NMS 下低分框通常不能抑制高分框，截断仍无法复现同分排序和运行环境。8 步的 ROI Car 命中 807 对 808，Cyc 573 对 574，AP11 末格变化放大了差距。保留 8 步作为与 Lite 的对齐口径，独立复评 4 步作为部署候选。

## 生成及 Reader

108 帧按 val 下标 0,12,…,1284，split19 严格加载 FFN、扩散及 Reader 权重，按与 Lite 相同的 CUDA FP32 流程重放。逐帧 Anchor 坐标全相等。27,569 个源中 24,641 个在三类框外，重建教师按组权重 87.68% 在框外。109,023 个扩散预测保留 108,754 个，8,120 个在车框内，回退时车点流出 0、流入 1。775 个目标按检测范围内中心选取，区别于官方 AP 忽略规则。

按同框单帧 LiDAR 最近邻 0.30 m、逐目标等权，参考空时跳过，生成空时覆盖记零。Car/Ped/Cyc 联合覆盖 41.64/63.76/60.39%，框内生成点表面精度 57.86/87.86/79.03%。Car 83/356 个框无生成点，关掉去噪器图像条件后联合覆盖 41.21%。Lite 对照为 41.03%、86/356 个空框。不能用整体几何退化解释 split19 的 ROI。CPU 同帧重放 Soft Mask 选择函数后，三类前景源 2929→6423，车辆源 1784→4164，但无源车辆 101→108。CPU/CUDA linspace 截断在少数槽上差 1，比较用同设备。离线 Mask 的收益不能外推到在线概率。

RHGM 将同一观测的语义视图加入 max，另增 real_count，改变 log1p(count) 和 Pillar Gate。完全相同的重复向量不改变 max，语义与标识变化才会改变获胜通道。Soft Mask 可在 Reader 内创建第二视图并以软权重累加计数。OSPE 原位填槽，未增加观测。关闭 RHGM 的运行同时移除这些作用，未隔离 count 和语义。共享编码器使用逐点 LayerNorm，实测和生成分开池化，只通过共享梯度相互影响。分开编码可以适配不同输入分布，11 月 25 日与 26 日还改变了语义表示和分类权重，不足以证明解绑单独提高 ROI。

## E0 与 E0-Mask 共享的结构和参数

```text
RGB → FFN ┬→ 四层特征 → F2V → Image BEV ──────────┐
          ├→ 原有局部图像条件 → XYZ DDIM → 生成点 ┐ │
          └→ 实测点投影 + 物理量 → OSPE → 实测点 ┤ │
                                               ↓ │
                            共享编码 → 分源池化 → Pillar Gate
                                               ↓ │
                         PillarNet → Radar BEV → 共识调制图像
                                        └→ 拼接卷积 + SE → 检测头
```

| 模块 | 输入及输出 | 参数 | 处理 |
|---|---|---:|---|
| FFN | RGB 3×1216×1936 → 64×304×484 和三层 64×152×242 |58,892,689|复用图像特征，含冻结参数|
| F2V | 四层 → 128×31×320×320 |33,152|保留原有投影与分层累加|
| XYZ 扩散 | 最多 256 源，4 槽，65 维条件及图像 → Q×3 |86,568|原局部注意力、状态采样与 4/8 步|
| OSPE | 10 物理量 + 4×64 → 32 SiLU → 4 Softmax → 8 |8,676|前景三概率补五个零，历史点参与条件，只有当前点计算分类 CE|
| 共享 Reader 编码 | 31→32，无偏置 Linear + LN + ReLU |1,056|独立版 2,112|
| 几何质量 | 29→32→1 |993|保留独立高斯目标 BCE，乘径向权重再除同源计数|
| 生成投影与 Pillar Gate | 32→32 和 68→32→32 |1,024 + 3,264|实测 max 加生成 weighted max 的门控残差|
| 雷达骨干及 neck | M×32 → 128×320×320 |3,536,480 + 701,440|保持体素尺度 0.16 m|
| Occupancy / 压高 / 共识 | 两路 128 通道 → 图像 BEV 空间调制 |238,849 + 508,160 + 4,545|仅一次空间调制|
| 融合卷积及 SE | 256→256，通道调制 |590,592 + 65,792|和空间调制作用不同|
| AnchorHeadSingle | 256 → 分类 18、框 42、方向 12 |18,504|保留既有评价接口|

总参数 64,691,784，可训练 22,189,544，Reader 含 OSPE 15,013。Lite 为 64,683,108/22,180,868，split 为 64,692,840/22,190,600。共享只减少 1,056 个参数，不降低逐点 Linear MAC。E0 相比 Lite 增加 8,676 个参数。只有无 Mask E0 省去分割预计算和候选排序。图像主干和体素投影仍然昂贵。

## 文件与验证

- pcdet/datasets/augmentor/data_augmentor.py 的 random_image_flip_fusion 只同步镜像 RGB、二维框和相关图，不再二次改变 3D GT。此分支内使用该联合增强的旧配置也会生效。原始分支不变。F2V 先逆 bda，两份新配置都显式打开 IMAGE_FLIP_AWARE，使反射与 OSPE/扩散的 W−1−u 一致。旧 YAML 不自动打开。原始 8 个训练样本复检，含翻转时 GT 中心误差按 0.01 m 显示为 0，雷达最大残差低于 1.5e−5 m。增强变更改变随机数消费顺序，应以新对照训练比较。
- tools/cfgs/hgsfusion/hgsfusion_vod_lite_aligned.yaml 复制 f8ea91e 的完整 Lite 配置并对齐图像翻转和本地预训练路径。仅作历史结构控制，仍需离线缓存。
- tools/cfgs/hgsfusion/hgsfusion_vod_ospe_online_lite_no_mask.yaml 设置 DATA_CONFIG 与 OnlineDiffusion 的 USE_OFFLINE_MASKS=false，ONLINE_FOREGROUND_FROM_RHGM=false，RAY_PROPOSAL_FACTOR=1，关闭掩码排序。不增加最终扩散预算。相比 8 选 4，直接采样 4 会改变随机数流与先验分布。生成点 8 维语义和 mask_score 置零，图像注意力与光度质量保留。质量头输入分布随之改变，旧权重需要再训练。
- pcdet/datasets/kitti/vod_dataset.py 的 __getitem__ 仅在无 Mask 对照中跳过离线掩码读取。online_radar_diffusion.py 构造器 211 行拒绝不兼容的掩码排序，_mask_at_uv 466 行统一处理 prior 与 final，调用点 516、804。默认旧配置使用原缓存。输入点 17 列，打包后 18 列，输出列数不变。
- 未重复实现 OSPE。vfe/pillarnet.py:27、pillarnet_modules/online_semantic_point_encoding.py:60–213、source_aware_pillar_encoder.py:337–500 复用既有实现。实测槽 19:27、27、28、29:31 分别表示概率、前景标志、可见性、来源。语义头 CE 权重 0.1，类别 0.1/1/2/2，图像输入 detach。质量 BCE 权重 0.1，sigma=0.5 m，噪声/集合各 0.1。质量头不预测前景。不要直接删除。consistency_dsm.py 是 RadarSupportedConsensusGate 的别名，原 Lite 和 RSC 共享相同共识运算，兼容键名 consistency_dsm。5×5 原始观测支持只看 raw 标志。保留一个 RSC，不另加 DSM。未加入额外 Query、邻域搜索、注意力或蒸馏。
- tests/test_ospe_fusion_flip.py 和 tests/test_ospe_online_lite.py 覆盖翻转、投影、配置、无缓存训练推理及非法组合。GPU 单批 AMP 反向通过，E0 禁止 get_virtual_point 和 get_diffusion_mask_maps，分类、共享编码、质量头、去噪器均有有限非零梯度。没有执行优化器更新。

## 运行与回退

从仓库根目录、hgsfusion 环境运行。各配置应使用同一资源设置与新标签，避免训练器自动续载旧目录。下方命令按两卡总微批 2、累积 2 设计。若要精确复现 Lite 四卡设置，两者同时改为四卡、总微批 4、累积 1。对齐后基线、E0-Mask 和 E0 都从预训练图像主干开始，固定 25 轮，验证 15–25，单独报告同轮及两种最佳轮，不能把修复收益归给 OSPE。

```bash
export PYTHONPATH=.
torchrun --standalone --nproc_per_node=2 tools/train.py --launcher pytorch --cfg_file tools/cfgs/hgsfusion/hgsfusion_vod_lite_aligned.yaml --batch_size 2 --accumulation_steps 2 --fix_random_seed --sync_bn --epochs 25 --extra_tag aligned_control_01
torchrun --standalone --nproc_per_node=2 tools/train.py --launcher pytorch --cfg_file tools/cfgs/hgsfusion/hgsfusion_vod_ospe_online_lite.yaml --batch_size 2 --accumulation_steps 2 --fix_random_seed --sync_bn --epochs 25 --extra_tag online_e0_mask_01
```

Lite e21 已严格加载到对齐控制。E0 可通过 --pretrained_model 部分加载 Lite（缺 OSPE）、split19（缺 shared_encoder，多出 real/generated_encoder）做快速热启动，禁止把不同架构当作 --ckpt 续训。共享 direct 的 e25 拥有相同编码器键，语义维度含义不同。复用前应核对加载日志和训练设置。保守起见重新训练语义、共享 Reader、质量头与下游适配，不移植优化器状态。直接速度复评只覆盖 MODEL.FusionVFE.OnlineDiffusion.STEPS_EVAL，保留同一权重、后处理与随机种子。

1. 优先运行上面的 E0-Mask。无 Mask 对照留待后续，将文件名改为 hgsfusion_vod_ospe_online_lite_no_mask.yaml，并使用新标签 online_e0_no_mask_01。主比较固定推理 8 步，独立测 4 步。每轮同时记录两种 mAP、各类 AP11/AP40、ROI 遮挡 1 的 Car 命中与 FP、无源率、生成数量、表面新增覆盖、延迟和峰值显存。接受条件为同一轮 EAA≥60.2570、ROI 接近或超过 82.3232、ROI Car 对照 87.1472。若不达标先检查语义槽与质量分分布，保留已验证权重。
2. E1 仅当 E0 不达标且源不足时尝试。将实测点 OSPE 计算提前到 FFN 之后，缓存按原始点索引对齐的概率，Reader 复用一次结果。以 1−P(BG) 分配 128 个网格去重槽，剩余 128 个从全局未选源补齐，前景不足回填。先冻结 E0 推理，不增加 Q。若前景源增多但无源车、ROI 或远区恶化，退回 E0。当前尚未启用此策略。
3. E2 仅当 E1 有效且监督仍偏背景时训练。用增强后源与同坐标 GT 判断前景，集合项组权重乘 1+I_fg 并重归一，噪声、质量标签和推理路径不变。与 E1 对照同初始化、同训练预算。若覆盖改善但 AP 下降则退回 E1。增量覆盖损失留待后验判断。


## 测量边界

[耗时和算量](profile.csv)采用同一工作树兼容实现。Lite e21、split19、mask16 严格加载，E0 是预训练图像主干和随机初始化的其余部分。单张 RTX 2080 Ti、FP32、batch 1，从验证集下标 0 开始每 79 帧取一帧，前 3 次热身，后 11 次同步计时全检测前向和后处理，不含读盘与 H2D。峰值为 PyTorch allocated，包含热身。不同模型分时测量，输出框数、负载与频率未控制，不能把差值当成结构净加速。00168 用 PyTorch profiler 仅合计 aten::conv2d、mm、addmm、bmm，按每乘加 2 FLOPs 同列换算 MAC。未覆盖稀疏算子、采样和 NMS 等，不能报告完整 FLOPs。B1 和 Lite 在验证时没有翻转，权重相同。没有测量历史离线缓存生产开销。

[几何距离分组](geometry_dist.csv)用雷达 XY 半径，[几何遮挡分组](geometry_occ.csv)使用原始遮挡码。两表为 split19 的 108 帧结果，均按目标计数，重叠框可能重复。empty 表示无框内生成点，no_source 表示无框内 Anchor。AP 诊断表使用相机深度，不能直接合并两种分组。

测试命令在项目根目录执行。

```bash
PYTHONPATH=.:tests python -m unittest test_ospe_fusion_flip test_ospe_online_lite test_local_point_set_diffusion test_ospe_independent_encoders test_online_semantic_point_encoding test_online_mask_semantic test_consistency_dsm test_shared_pillar_reader test_image_depth_supervision
```

## Lite D 续训复核

[ROI 逐目标复核和原始特征对照](lite_d_roi.md)补充了 12 月 13 日已评估的第 15–23 轮。上面的两条命令已显式加入历史训练使用的 SyncBN。
