# 从零初始化扩散＋图像深度分布监督（2026-10-24）

2026-10-27：本文记录10月24日启动的历史实验；当前主配置已关闭整个图像深度分支，见[新控制实验说明](run_no_image_depth_2026-10-27.md)。历史配置保存在原实验目录和source_snapshot中。

用户要求移除小样本扩散初始化，并明确确认同时开启图像深度分布监督。当前全量主配置为 `tools/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend.yaml`。

## 初始化

扩散条件编码器、参考深度头、去噪 MLP、图像 cross-attention 均随机初始化，不读取 `diffusion_debug01/checkpoints/depth_1d_proxy_4ep.pt`。只复用模型实现代码；引用旧目录下的类不等于读取旧权重。通用图像 ResNet/DeepLab 预训练保留，与小样本扩散初始化不同；深度输出类别数不一致的最终分类卷积由现有加载逻辑重新初始化。

旧文件元数据确认：8个训练帧、2320个匹配候选、4个epoch。此前沿用该初始化没有与当前结构的随机初始化做过对照，当前入口按用户要求移除这项依赖。

```yaml
OnlineDiffusion:
  INITIALIZATION: random
  CANDIDATE_CONFIG:
    SEED: 42
    SIGMA_RANGE_M: 0.4
    SIGMA_AZ_DEG: 1.0
    SIGMA_EL_DEG: 0.5
    PATCH_SIZE: 9
  TRAIN_CONDITION_ENCODER: true
```

候选扰动参数从权重文件移到 YAML，数值保持原样。random 模式下配置非空 CHECKPOINT 会报错，避免误加载。随机条件编码器必须可训练，x0 必须来自 LiDAR，防止误用随机冻结的 proxy 教师。历史配置带 CHECKPOINT、缺少 INITIALIZATION 时仍走旧初始化，供旧实验复现。

归一化尺度仍为固定 2 m；没有同时引入可学习尺度。生成点仍沿固定相机射线调整深度。原来的直接 LiDAR、S1、三维表面监督，以及连续 Reader 质量 BCE 都保留。

## 参考深度头的直接监督

后续按用户要求开启 `REFERENCE_DEPTH_SUPERVISION: {ENABLED: true, WEIGHT: 0.1, BETA: 0.5}`。原来 `base.depth_head` 只通过扩散条件间接学习；现在增加独立的米制深度损失：

```text
reference_shift = 5 * tanh(base.depth_head(radar_condition))
Z_ref = stop_gradient(Z_prior) + reference_shift
R = weighted SmoothL1(Z_ref, stop_gradient(Z_teacher), beta=0.5 m)
L_ref = 0.1 * (R_direct + c_weak * R_S1 + c_surface * R_surface)
```

三条路径复用原有几何教师的目标、有效样本和支持权重，不新增关联、不把未匹配点当负例。直接项除以权重和；S1/表面项除以原有效查询数量，低置信监督的绝对强度仍被衰减。`c_weak` 最高0.25、100次成功更新预热；`c_surface` 为现有表面系数除以DEPTH_WEIGHT，当前最高0.25、500次成功更新预热，因此三路参考深度损失的最终最高系数为0.1/0.025/0.025。

参考残差保留原tanh边界±5m，不经过最终生成点的射线范围截断，以免参考误差大时梯度被截断。该独立损失只通过参考头和雷达条件编码器反传，不经过去噪器；原来的去噪、生成深度、检测损失仍可通过条件路径间接训练参考头。LiDAR仍提供真实x0残差标签，参考头不会替代x0标签，最终深度仍为 `Z_prior + diffusion_shift`，不会再叠加一次reference_shift。

参考项已加入OnlineDiffusion返回的loss，经现有CaDDN汇入总损失，没有重复相加。缺省不启用该项的旧配置仍保持旧行为。推理不计算参考监督，不读取LiDAR，网络参数名/形状不变；同一组权重下开关不改变推理输出。

TensorBoard新增 `diffusion_reference_loss`、各路 `diffusion_reference_{direct,weak,surface}_loss_raw/loss_weighted/mae_m/count`。loss按实际有输出帧取平均，count为正权重监督点数，MAE为各帧内部按教师权重计算的参考深度误差，再对帧取平均；无有效标签时记录0，应结合count解读。训练日志同步打印参考loss、三路MAE与数量。

## 图像深度分支

`ImageVFE.USE_DEPTH=True`：图像分类器输出每像素 81 类 logits，80 个有效深度区间采用 LID 划分，范围 1–51.2 m；额外一类保留原网络无效/范围外类别的结构。Softmax 后丢弃最后一类，以有效深度概率加权图像特征，再进入 F2V。图像深度预测在推理时也运行，但无需 LiDAR。

本地没有 `depth_2` PNG，训练直接复用在线扩散已经加载的**真实 LiDAR 相机 Z 深度图**：

1. 输入图仍处于原相机视角，按训练图像的 `flip_x` 在有效宽度内反射像素。
2. 映射到图像深度 logits 分辨率，同一格多个 LiDAR 观测保留最近正深度，避免与空像素取均值。
3. 将正深度离散为区间标签。未观测、非有限、范围外位置忽略，不作为负标签或无效类别真值。
4. Focal α=0.25、γ=2.0；按增强后的2D框区分前景/背景，权重13/1，最终系数3.0。分母是有效监督像素数，空标签返回可反传的零损失。

```text
L_image_depth = 3 * sum(valid * fg_bg_weight * focal(logits, depth_bin)) / max(sum(valid), 1)
L_total = L_detector + L_DSM + (L_diffusion_original + L_ref) + L_reader_quality + L_image_depth
```

新增 TensorBoard 指标：`loss_depth`/`ddn_loss` 为加权后的同一图像深度项，不能重复相加；`image_depth_valid_count`、`image_depth_valid_fraction` 记录图像监督量。ResNet主干继续冻结；深度分类头训练。多尺度channel_reduce与扩散attention仍通过检测和扩散损失训练。训练入口的 `--sync_bn` 会覆盖新增深度分类器中的 BN，包括 ASPP 全局池化分支。

## 特征、翻转与显存

DepthFFN 开启深度后仍输出原多尺度二维 `features`，用于扩散 cross-attention。F2V 使用预测深度 logits，而非 LiDAR 深度，保证训练/推理输入一致。

`DEFER_FRUSTUM=True` 与 `FACTORIZED_DEPTH=True` 配对开启：在各尺度 F2V checkpoint 内按 `DEPTH_CHANNEL_CHUNK=16` 分通道临时构建 `F_image * softmax(depth_logits)`，采样并投影后释放中间体，避免完整深度体长期留存。1×1×1投影使用等价逐体素矩阵乘法，避免11GB显卡上FP32验证阶段的cuDNN卷积算法/工作区限制。计算公式与显式构建深度体和原1×1×1卷积一致，已加入输出和反向梯度一致性检查。BN 保持在 checkpoint 外，避免重复更新运行统计。

F2V的 `USE_CHECKPOINT=True` 是激活重计算以节省显存，不是加载预训练权重。

`IMAGE_FLIP_AWARE=True` 同时反射 F2V 采样网格，使用各帧有效图像宽度，避免图像翻转后深度概率与三维网格错位。旧配置默认不开启这些新行为。

## 启动

```bash
cd /home/zhangyan/code/hgsfusion-research
TRAIN_GPUS=0,1,2,3 bash tools/research/run_diffusion_shared_reader_full.sh
```

四卡、每卡 batch=1、25 epochs；训练后只评测 epoch15–25，共11轮。初始LR1e-4，OneCycle峰值1e-3，前40%迭代升LR，后60%衰减。默认新目录：

```text
output/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend/
  diffusion_shared_reader_scratch_image_depth_ref_full_<时间戳>/
```

不从旧全量实验恢复优化器，不自动启动训练。run_manifest 标记扩散 random、图像深度已启用，initial_weights 仅记录通用图像预训练权重，并保存新增图像分支源码快照。

## 文件与检查

- `online_radar_diffusion.py`：显式 random/checkpoint 初始化，随机模式无文件读取依赖。
- 同一模块的 `_reference_depth_loss`：直接监督参考深度头，复用三路教师和预热，通过现有loss返回路径加入总损失。
- 主 YAML、训练入口、`run_s1_quality_full.sh`：配置/输出目录、启动检查、初始化清单与源码快照。
- `diffusion_online/image_depth_supervision.py`：稀疏深度标签、2D框缩放、翻转网格。
- `depth_ffn.py`、`frustum_to_voxel_multi_scale.py`、`fusion_vfe.py`：图像深度特征路径和 cross-attention 共存，按尺度构建深度体。
- `ddn_loss.py`、`balancer.py`：仅有效 LiDAR 标签的 Focal，以及空标签零损失。
- `tools/train_utils/train_utils.py`：连续质量日志改为读取target MSE/MAE，避免访问已移除的Brier字段；增加图像深度损失/监督量日志。
- 后端检查器和相关测试：明确允许新的图像深度分支，仍检查原雷达骨干、DSM/SE、检测头及优化器设置。
- 随机初始化、图像深度监督、连续质量测试与真实数据检查：`output/test/1024/scratch_image_depth/`。

当前版本同时改变初始化和图像深度分支，单次全量结果不能单独归因于其中一项。旧实验配置和源文件快照保留，可用于后续消融。

已通过115项单元测试，包括仅随机初始化时不打开权重文件、空LiDAR图零梯度、图像翻转/批次padding对齐、深度体分块与矩阵投影的输出及梯度一致性、AMP偏置不提升输出精度、训练日志兼容。

单卡真实数据两次AMP优化器更新和无LiDAR推理通过；分块版本两帧峰值分配约6.1–6.3GiB。单卡batch=1检查仅将ASPP全局1×1池化BN设为eval；正式四卡入口使用SyncBN。

四卡小检查仅用8训练帧、4验证帧、1epoch/2步。两步总日程不足以用默认0.4预热比例（取整后为零步），小检查临时改成0.5；正式25轮全量配置仍为0.4。该检查只验证训练、保存和验证流程，AP不作性能结论。

最终四卡两步训练已完成，AMP128、零跳步，去噪器梯度有限且35个可训练参数张量均无缺失；第1步rank0峰值分配5.64GiB。checkpoint保存、重新加载及四帧FP32验证通过。日志为 `output/test/1024/scratch_image_depth/ddp_smoke_verified.log`。

上述四卡检查为加入参考头直接监督之前的版本；参考监督更新的检查与源码快照单独记录在 `output/test/1024/reference_depth/`。

参考监督版本通过124项测试（新增9项），两帧真实数据AMP优化器更新及无LiDAR推理通过。隔离参考loss反传时，condition/depth_head有有限非零梯度、denoiser没有梯度；开关只改变训练损失，不改变同一组权重下的生成几何和推理结果。启动前全数据、源文件快照、随机初始化与epoch15–25验证范围检查通过。没有启动全量训练。
