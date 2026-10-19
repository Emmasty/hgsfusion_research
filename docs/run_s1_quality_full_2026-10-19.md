# S1 + β=0.5 + Reader 几何质量监督：全量训练

配置：`tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_quality.yaml`。

这是一次新实验：检测器重新初始化，沿用原配置的图像预训练权重和 diffusion 初始权重，不加载 epoch19 或 pilot500 权重；优化器、scheduler、AMP scaler 从头建立。训练集 5139 帧、验证集 1296 帧；四卡、每卡 batch=1、25 epochs，1285 iterations/epoch，合计 32125 次迭代。AMP 跳步不算成功优化步。

## 直接启动

在仓库中运行：

```bash
TRAIN_GPUS=0,1,2,3 bash tools/research/run_s1_quality_full.sh
```

默认使用 `/home/zhangyan/.conda/envs/hgsfusion/bin/python`。自动生成带时间戳的实验目录，避免误续训；指定名称可用：

```bash
TRAIN_GPUS=0,1,2,3 TRAIN_TAG=s1_beta05_quality_full_1019 \
  bash tools/research/run_s1_quality_full.sh
```

仅查看命令，不训练、不创建目录：

```bash
TRAIN_DRY_RUN=1 bash tools/research/run_s1_quality_full.sh
```

输出：`output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_quality/<TRAIN_TAG>/`。权重直接写入该目录下的 `ckpt/`，不需要额外运行 prepare_ckpt_dir 或访问外部权重仓库。脚本保存代码快照、源文件和初始化权重 SHA256、完整数据数量到 `source_snapshot/`、`run_manifest.json`。

默认 SyncBN、固定随机种子、AMP init_scale=128；每轮保存权重，训练结束自动评估所有 25 轮。训练过程仍按原入口运行，并非每轮结束立即评估。

## 三项变化

1. `DEPTH_LOSS_BETA: 0.5`：原 2px 直接深度损失和 S1 弱深度损失都使用 camera-Z 米单位的 SmoothL1 β=0.5；noise MSE 不变。老配置缺省 β=1，旧实验行为保留。
2. S1：原 2px 监督保留，另用 reachable-first 6px 邻域补充直接未匹配的点，先筛射线可达的 LiDAR 支持，再检查深度跨度≤2m。弱标签保留像素距离权重及原始支持像素质量上限。弱项系数 λ(s)=0.25 min(s/100,1)，s 为本次 forward 之前的累计成功优化步数。正式训练循环现在设置这个计数，checkpoint 保存恢复；AMP 跳步不推进。旧 checkpoint 缺少精确计数时回退到累计 iteration。
3. `GEOMETRY_QUALITY.ENABLED: True`：新点级质量头输入 detached 的29维生成点特征，结构29→32→1，ReLU，末层零初始化。新配置中替代原先由检测损失学习的点级 reliability；不另加前景硬筛选，不对 Pillar 通道门控强加几何 BCE。

## 质量标签和梯度路径

只在训练阶段生成标签，且与最终进入 Reader 的生成点逐一对齐：

`y_i = 1[abs(stopgrad(Z_generated_i) - Z_teacher_i) < 0.5m]`。

这里 Z 是增强前的相机深度。0.5m 是工程质量容差，不等于检测 IoU 阈值。无匹配、关联歧义、不可达参考不当负例；S1 新增参考仍为弱标签，不视为精确表面真值。

每帧质量损失：

```text
BCE_direct = sum(w_direct * BCE(logit,y)) / sum(w_direct)
BCE_weak   = sum(w_weak * BCE(logit,y)) / N_weak
L_quality  = 0.1 * (BCE_direct + λ(s) * BCE_weak)
```

按 batch 中各帧平均，无标签帧为0；弱项沿用 S1 原始支持质量上限，除以弱标签数而非权重和，防止小置信度被归一化抵消。该版本不使用 pos_weight/focal，保留普通 BCE 的质量估计含义，但是否校准仍需留出数据验证。

Reader 使用 `stopgrad(sigmoid(logit)) * geometry_score / N_source` 聚合生成信息，低质量仍为软衰减，所有物理有效生成点进入相同 Pillar 网格。`sigmoid(logit)` 是质量头输出；与径向先验 geometry_score 相乘后的最终聚合权重不能解释为校准概率。

质量头只有质量 BCE 梯度；其输入及标签均 detach，质量 BCE 不改变生成器、点编码器或 Pillar 门控。检测损失继续训练真实/生成编码器、生成几何、投影和通道门控，但不能直接抬高质量头分数。原深度及噪声损失继续训练生成器和条件编码器。总损失额外加上 L_quality。

推理只需要雷达、图像与生成元数据，不读取 LiDAR 深度、质量标签或 GT；新增标签字段不作为输入特征。

## 日志与检查

- `S1 weak supervision`：直接/新增/总监督点数、有效弱监督质量、预热系数、弱损失。
- `Reader quality`：独立 loss、直接/弱 BCE、监督点数、正例比例、预测均值和 Brier。此处为训练批次指标，不能当成验证集校准结论。
- 增加 gate 标准差、纯生成/混合 Pillar 分组均值，避免仅看全局0.312均值。
- `successful_optimizer_steps` 也写入 TensorBoard 和 checkpoint；原 GradScaler 跨 epoch 持续使用并随 checkpoint 恢复。
- 短检查发现训练结束时其他 rank 可能抢先读取 rank 0 尚未写完的 checkpoint；正式入口已增加结束同步，checkpoint 改为临时文件完整写入后原子替换。

CPU 回归：`python -m unittest discover -s tests -v`，53 项通过。覆盖质量头学习方向、梯度隔离、未知标签忽略、弱监督权重、目标对齐、LiDAR-free 推理、β配置、AMP跳步及恢复等。

四卡正式入口短检查结果及恢复检查另见 `output/test/1019/s1_quality_implementation_checks.json`。该检查不用于判断 AP 收益。

## 恢复中断的本实验

新实验脚本故意拒绝已有输出目录。需要恢复时使用同一配置、同一 tag 和本实验的 checkpoint：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=2 \
/home/zhangyan/.conda/envs/hgsfusion/bin/python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=4 tools/train.py \
  --launcher pytorch \
  --cfg_file tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_quality.yaml \
  --extra_tag YOUR_TAG --batch_size 4 --epochs 25 --workers 4 \
  --sync_bn --fix_random_seed --use_amp --wo_gpu_stat \
  --num_epochs_to_eval 25 \
  --ckpt output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_quality/YOUR_TAG/ckpt/checkpoint_epoch_N.pth
```

旧 Reader 的 checkpoint 与新质量头结构不同，不应使用旧权重作为本实验的断点续训权重。保留旧配置可继续评估旧实验。
