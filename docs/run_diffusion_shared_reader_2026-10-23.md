# Diffusion＋共享Reader＋原HGSFusion DSM/SE：全量训练

2026-10-24 更新：当前主配置的 Reader 质量标签已改为连续 Gaussian 目标＋BCE，见 [连续质量版本说明](run_continuous_reader_quality_2026-10-24.md)。10 月 23 日旧实验的源文件快照仍保留硬标签实现。

2026-10-27 更新：当前扩散从零初始化，保留参考头直接LiDAR监督，关闭图像深度预测、图像深度loss及深度概率加权F2V。详见 [关闭图像深度的控制实验](run_no_image_depth_2026-10-27.md)。[10月24日说明](run_scratch_image_depth_2026-10-24.md)记录上一版已完成实验。

## 当前启用的结构

保留当前diffusion前端：雷达条件与扩散状态作Q、局部多尺度图像特征作K/V；LiDAR残差x0、直接监督、S1 reachable6、局部三维表面监督；射线可达约束与虚拟点属性修正。

Reader采用共享MLP＋LayerNorm；真实测量与生成点分别聚合，生成分支保留可靠性、几何和来源数量权重、Pillar残差门控和独立几何质量BCE。

输入恢复三类角色：原始真实雷达点(1,1)、原缓存中的前景真实点语义副本(0,0)、diffusion生成点(0,1)。前景副本属于真实测量，不加入生成点元数据，不套用生成可靠性权重。缓存中的RHGM虚拟点不会输入检测器。

Reader之后恢复原HGSFusion：Pillar稀疏骨干与neck、RadarOccupancy2DV2＋ASPP＋占据focal监督、FusionAfterBEVSEDirect以及原检测头。没有使用Source-group后端attention和ImageBEVProjector。

**当前版本与原HGSFusion的差异包含diffusion和Reader。** 图像检测路径恢复原F2V，保留原DSM/SE；当前仍不是“只有致密化不同”的严格原Reader对照。

## Reader的实际计算

三类点打包到共同31维证据空间，采用同一个MLP（31→32）、LayerNorm和ReLU，不使用两套点编码器。原始点语义占位值不会被当作类别；前景点八维语义和两位类型标志实际参与共享编码。生成点则保留来源属性、深度、位移、几何与Doppler置信度等证据。

设共享编码器为φ，一个pillar内的真实测量集合包含原始点及前景副本M，生成集合为G，则：

```text
f_measured = channelwise_max_i∈M φ(input_i)
w_j = stop_gradient(q_j) × geometry_j / K_source(j)
f_generated = channelwise_max_j∈G [w_j × φ(input_j)]
F_pillar = f_measured + sigmoid(gate_input) × projection(f_generated)
```

权重作用于编码/LN之后、max pooling之前；没有再除以权重和，避免低可靠性被归一化抵消。它是加权max，不是旧版本的加权求和/均值。同来源数量惩罚在max下会衰减单点幅度，不能沿用“复制候选后输出完全不变”的旧均值聚合解释。

质量头保持独立BCE。当前标签为 `exp(-0.5*(深度误差/0.5m)^2)`；直接、S1和表面三路采用相同连续映射，保留各自教师置信度及支持预算。缺失标签不作为负例。质量头输入和用于检测聚合的质量分数仍detach；检测梯度训练共享编码器、门控及生成几何，质量头通过自身BCE训练。

总损失为检测loss＋原占据loss＋diffusion几何/noise辅助loss（含参考深度头监督）＋Reader质量loss。参考深度直接项权重0.1、β=0.5m；质量loss权重0.1。当前不计算图像深度Focal；YAML保留的FFN.LOSS定义不参与总损失。

## 直接启动

```bash
cd /home/zhangyan/code/hgsfusion-research
TRAIN_GPUS=0,1,2,3 bash tools/research/run_diffusion_shared_reader_full.sh
```

脚本使用 `/home/zhangyan/.conda/envs/hgsfusion/bin/python`，不需要先激活环境。四卡必须空闲，脚本不自动选择设备。默认新建带时间戳的目录，不复用旧实验checkpoint。

固定名称可使用：

```bash
TRAIN_GPUS=0,1,2,3 TRAIN_TAG=shared_reader_dsm_se_v1 \
  bash tools/research/run_diffusion_shared_reader_full.sh
```

已有同名目录时会退出，避免自动续训到不兼容结构。

输出：

```text
output/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend/
  diffusion_shared_reader_scratch_no_image_depth_ref_full_<时间戳>/
```

包括日志、TensorBoard、checkpoint、验证结果、源文件快照和run_manifest。脚本启动前校验原DSM/SE及骨干/检测头配置一致性，检查全数据规模、初始化权重、mask目录、LiDAR目录和全部原前景缓存。

## 命令开启的训练参数

| 参数 | 实际值/行为 |
|---|---|
| GPU/DDP | CUDA_VISIBLE_DEVICES=0,1,2,3；torchrun四进程，单机 |
| batch | 总batch=4，每卡1 |
| 数据 | 全训练5139帧、验证1296帧，PILOT限制=0 |
| epoch | 25 |
| workers | 每进程4，可用TRAIN_WORKERS覆盖 |
| SyncBN | 开启，作用于仍使用BN的网络模块；Reader仍为LN |
| AMP | 开启；初始GradScaler=128，跨epoch保留与恢复 |
| 随机种子 | fix_random_seed，666＋rank |
| 优化器 | Adam OneCycle，weight_decay=0.01，梯度裁剪=10 |
| 学习率 | 起始1e-4，前40%迭代升到1e-3，之后衰减，末端约1e-8 |
| 初始化 | 新检测器＋通用图像预训练；扩散从零初始化，新优化器，未加载小样本扩散或上轮全量权重 |
| checkpoint | 每epoch保存、最多30个；600秒一次时间保存 |
| 评测 | 训练完成后只评测epoch 15–25的checkpoint，包含第15轮，共11轮 |
| GPU状态日志 | wo_gpu_stat开启 |
| OMP | 默认2线程 |

预览展开命令而不启动：

```bash
TRAIN_DRY_RUN=1 bash tools/research/run_diffusion_shared_reader_full.sh
```

## 模型开关

| 配置 | 值 |
|---|---|
| ONLINE_FOREGROUND_FROM_RHGM | True，加载前景真实点语义副本 |
| ENCODING_TYPE | source_aware |
| SHARED_POINT_ENCODER | True，真正共享一套点MLP |
| INCLUDE_FOREGROUND | True，(0,0)按测量路由 |
| GENERATED_POOLING | weighted_max |
| REAL_POINTS_ONLY | False，生成点实际进入Pillar骨干 |
| GEOMETRY_QUALITY.ENABLED | True，连续Gaussian目标＋BCE，σ=0.5m，权重0.1 |
| GENERATED_GATE_INIT | 0.1 |
| RadarOccupancy | RadarOccupancy2DV2，USE_ASPP=True，USE_OCC_LOSS=True |
| FUSION_AFTER_BEV | FusionAfterBEVSEDirect |
| TRAIN_CONDITION_ENCODER | True；旧patch image_encoder仍冻结且不执行 |
| INITIALIZATION | random；主配置没有扩散CHECKPOINT |
| ImageVFE.USE_DEPTH | False；恢复原图像F2V，不预测图像深度或计算图像深度loss |
| IMAGE_CROSS_ATTENTION | True；4尺度×3×3=36个局部token，64维，4头 |
| 图像主干 | ResNet101权重冻结，channel_reduce继续训练 |
| MAX_ANCHORS/SAMPLES_PER_ANCHOR | 256/4，过滤前最多1024个生成点 |
| STEPS_TRAIN/STEPS_EVAL | 4/8 |
| X0_TARGET | lidar_depth_residual |
| DEPTH_LOSS_BETA | 0.5m |
| DEPTH_WEIGHT/NOISE_WEIGHT | 0.1/0.1 |
| WEAK_TEACHER/WEAK_WEIGHT | reachable6/0.25，100次成功更新warmup |
| SURFACE_SUPERVISION | True，权重0.025，500次成功更新warmup |
| RAY_CONSTRAINTS | True；仍为固定射线深度残差，表面只作监督 |
| MAX_RESIDUAL_M/RADAR_RANGE_TOLERANCE_M | 3.0m/2.0m |
| 前景约束 | diffusion的候选选择继续使用软支持，不要求所有生成点落在前景 |
| VIRTUAL_ATTRIBUTE_MODE | source_context，保留当前RCS解释及Doppler修正 |
| DOPPLER_MAX_ANGLE_DEG/PRIOR_CONFIDENCE | 10度/0.25 |
| EXPORT_QUALITY_TARGETS | True，只用于训练质量头 |

## 修改文件与验证

- `pcdet/datasets/kitti/vod_dataset.py`：新开关下恢复缓存前景测量的语义副本；旧online模式输入保持一致。
- `pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py`：新增共享点MLP、31维对齐输入、前景测量路由及加权max；旧独立编码/均值聚合仍按旧配置工作。
- `pcdet/models/backbones_3d/vfe/pillarnet.py`：传递新Reader配置。
- `pcdet/models/backbones_3d/vfe/fusion_vfe.py`：可选隔离diffusion构建的随机数消耗。
- `tools/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend.yaml`：完整新实验配置。
- `tools/research/run_diffusion_shared_reader_full.sh`、`run_s1_quality_full.sh`：四卡新目录入口及预检/源码快照。
- `tools/research/check_diffusion_hgsfusion_backend.py`：明确把Reader列为差异，核验其余检测后端与原版一致，不把它报告为整个模型完全相同。
- 新增Reader与配置/数据路由测试，并扩展现有GPU集成检查。

验证：93项unittest全部通过；执行了真实数据两次AMP forward/backward及隔离的优化器更新，梯度有限，原occupancy、SE、共享Reader、质量头和扩散Q/K/V均有非零梯度。检测/占据目标对生成XYZ有非零梯度。验证样本中分别有112/16个前景副本和1008/987个生成点。

无LiDAR推理通过，输入中无diffusion_depth_map/surface_points，dense logits和boxes有限。该检查使用新初始化模型，预测框为0不代表正式性能；这里只验证数据与计算图接通。没有启动全量训练，也没有保存新的训练权重。

结果文件：`output/test/1023/diffusion_shared_reader/smoke/results.json`；测试日志、真实预检产生的manifest和命令展开记录位于同目录上级。

另有 `run_diffusion_hgsfusion_backend_full.sh` 对照入口，选择完全原split/BN Reader并关闭Reader质量头；它与本报告推荐的共享Reader版本是不同配置。
