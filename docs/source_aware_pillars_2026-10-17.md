# 2026-10-17：真实点与生成点分别编码、聚合，再在 pillar 内融合

已实现新的 `source_aware` reader，并在独立配置
`tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_source_pillars.yaml` 中启用。
原 LiDAR geometry 配置继续用于复现上一轮；本次没有开始完整25轮训练或保存新训练权重。

## 点流与空间融合

```text
真实点 → 真实点 MLP + LayerNorm → 每个 pillar 独立 max ─────┐
                                                         ├→ 通道门控残差融合 → 原空间骨干 → 原 neck
生成点 → 生成点 MLP + LayerNorm → 可靠性与来源归一化聚合 ───┘
```

两条点编码器参数和归一化层独立，使用同一0.16m网格的占据并集。仅有真实点、两者共存、
仅有生成点三种 pillar 都被保留。生成点因此能建立新占据，并在骨干内部参与空间传播。
输出保持32通道，后续 `SpMiddlePillarEncoder18`、FPN neck、图像分支和后端融合结构保持原配置。
后端雷达 BEV 现在已经包含生成几何，不能再将它解释为纯真实点特征。

真实点输入10维：XYZ/尺度、实测RCS/两种径向速度/扫描编号、相对pillar中心的偏移。
生成点输入29维：XYZ、中心偏移、相对来源偏移、射线深度修正、先验相机深度、几何先验分数、
来源锚点4维属性、带可信权重的2维投影Doppler及其可信权重、8维图像类别支持、前景分数、图像质量。
两种点的内部特征维度独立于原17列点格式，原点张量和后端来源元数据仍保持原约定。

生成位置的RCS零占位不作为输入测量；来源RCS/Doppler只进入明确的来源上下文列。
投影Doppler的有效性与权重继续沿用原 `source_context` 约定；历史扫描编号不作为秒数使用。

真实点独立聚合：`R_b = max(phi_real(f_i))`。
生成点权重：`q_j = sigmoid(reliability(phi_gen(f_j))) * geometry_score_j`，
`w_j = q_j / N_source(j)`，其中N只统计同帧、同来源、有效范围内的生成点。
聚合为：`G_b = sum(w_j * phi_gen(f_j)) / max(1, sum(w_j))`。
分母下限保留低可靠性对应的幅度衰减；完整重复同一来源的候选不会提高其总贡献。
q目前是可学习的特征权重，未以LiDAR标签校准，不能解释为几何正确率。

融合为：`H_b = R_b + sigmoid(gate_b) * W_gen(G_b)`。
通道门控输入为R、G、两类点存在标志、真实点数的log1p及生成权重质量。
门控初值0.1，之后按pillar、通道学习。生成投影不使用bias，且无生成点时残差显式为零。
真实点特征不会与生成点共同竞争同一次max，但融合后的空间卷积会共同处理两类证据。

## 前景与监督范围

前景仍为软提示。生成器的图像评分、保留雷达候选位置与原物理限制均未改动；新reader中也没有
前景阈值、类别硬筛选或 `mask_score > 0` 的入网条件。零前景支持只改变条件特征，不删除生成点。
只有非有限坐标、越出原空间范围等几何无效点被过滤。索引计算处理了float32上边界舍入，
防止仍在范围内的点被映射到下一个batch或越出网格。

本模块不读取LiDAR深度、GT框或监督匹配标志。所有有效生成点都参与reader，是否匹配LiDAR
仅影响生成器的辅助损失。LiDAR搜索半径仍是2px，监督覆盖改进A/B尚未加入本配置。
pillar归属离散，点内几何特征保持梯度；无LiDAR时，检测特征仍能将梯度传回生成器。

新路径使用原生torch索引、max规约与加权求和建立稀疏输入，不修改原自定义CUDA算子。
PillarNet继续在FP32边界内执行，外部训练仍可使用AMP。

## 代码与日志

- `pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py`：两类编码器、来源归一化、共同网格与门控融合。
- `pcdet/models/backbones_3d/vfe/pillarnet.py`：按 `ENCODING_TYPE: source_aware` 选择reader并传入 `diffusion_groups`。
- `pcdet/models/detectors/caddn.py`：将reader诊断写入训练指标。
- `tools/train_utils/train_utils.py`：按已有日志频率打印真实/生成点数、两类pillar数、新增pillar数、平均权重、门控及reader残差范数比。
- `tests/test_source_aware_pillars.py`：8项针对该路径的CPU检查。
- `tools/research/smoke_source_aware_pillars.py`：可重跑的真实数据AMP/DDP检查。

元数据必须与每帧生成点严格同序；数量或坐标不匹配时直接报错，避免将错误来源属性关联到点。

## 验证记录

完整CPU检查30项通过，其中新增8项覆盖独立真实点保留、零前景新占据、来源重复不增益、
低权重幅度衰减、跨batch网格、空分支、元数据错序、未知RCS与来源上下文、
无LiDAR梯度回传及网格上边界。

四卡2080Ti、每卡batch1、SyncBN、AMP：每卡2个真实训练batch，随后每卡1个无LiDAR/GT框的
推理batch通过。第二步将前景分数和类别图全部置零，仍有生成点进入新pillar。
8个训练batch中，生成点980–1016个/帧，生成点独占pillar为708–821个/帧。
两套编码器、可靠性权重、生成投影、pillar门控、去噪器及条件编码器梯度有限、非零，
这些模块没有缺失梯度张量。实测峰值分配显存约5.12GiB/卡，仅代表本次短检查。
检查使用保守AMP scale128，全程未降低scale；不代表正式训练的65536初始scale不需要适应。

最终逐卡结果见：
`output/analysis/source_aware_pillars_20261017/smoke_ddp4_amp_final/result_rank*.json`。

复查CPU：

```bash
conda activate hgsfusion
python -m unittest discover -s tests -v
```

复查四卡计算：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
  --nproc_per_node=4 --master_port=29673 \
  tools/research/smoke_source_aware_pillars.py \
  --launcher pytorch --amp --steps 2 \
  --output output/analysis/source_aware_pillars_manual_check
```

## 正式训练入口（尚未执行）

新reader参数与旧reader的输入/归一化不同，使用独立实验目录，从原pilot与图像预训练初始化
重新训练；不向此命令传入旧实验的 `--ckpt`。共享骨干结构一致不代表不同reader构造过程后
所有随机初始化权重逐元素一致；本实验不能被解释成只更改一个入网开关的消融。

先将新实验的checkpoint目录连接到既有挂载存储，再开始训练。第一条使用脚本入口，
避免本环境中第三方 `tools` 包遮蔽本仓库命名空间：

```bash
conda activate hgsfusion
cd /home/zhangyan/code/hgsfusion-research
python tools/research/prepare_ckpt_dir.py \
  --dataset hgsfusion_vod_online_diffusion_source_pillars \
  --tag source_pillars_swinL_full

CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
  --nproc_per_node=4 --master_port=29675 tools/train.py \
  --launcher pytorch \
  --cfg_file tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_source_pillars.yaml \
  --extra_tag source_pillars_swinL_full \
  --batch_size 4 --workers 2 --epochs 25 \
  --sync_bn --use_amp --fix_random_seed --wo_gpu_stat
```

正式结果需要比较两区域各类AP，尤其是Car；新增pillar数量和梯度连通只证明实现可用，
不代表检测精度已经提高。
