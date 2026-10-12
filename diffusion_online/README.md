# VoD 在线 Diffusion + Mask2Former + 检测训练

此试验将 RHGM 离线点文件替换为每次 detector forward 中的雷达锚点扩散采样。图像编码、雷达 PillarNet、BEV 融合和检测头维持原有位置。原始雷达点始终保留。

Mask2Former Swin-L 仅预先生成实例分割图，Diffusion **不离线生成点**。每个训练 batch 从分割图读取候选像素的置信分数和类别，同时读取训练帧的稀疏 LiDAR 深度图作为深度损失目标。验证和推理不读取 LiDAR。掩码缺失会直接报错，不能静默置零；掩码内外的有效雷达锚点都能产生候选点。

试验范围是固定抽样的 512 个官方 train 帧、128 个官方 val 帧，每帧最多 256 个雷达锚点，每点 4 个候选，共 5 个 epoch。现有去噪器从 `diffusion_debug01/checkpoints/depth_1d_proxy_4ep.pt` 初始化并继续训练；其 x0 仍是冻结基础模型的代理残差，LiDAR 通过深度损失反向传播到在线采样器。检测损失也会经连续的 Pillar 特征回传到生成坐标，柱子归属本身仍是离散操作。

## 生成分割条件

在仓库根目录执行。分割结果写入原始 VoD 雷达数据集的 `training/mask2former_swinL_t03/`，按帧命名；已存在且模型、阈值一致的文件会跳过，可中断后重跑。`--scope train` 覆盖官方全部 5,139 张训练图像。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
NUM_GPUS=5 bash diffusion_online/run_swinl_train.sh
"$PY" diffusion_online/prepare_masks.py check --scope train
```

五个分片分别使用 GPU 0–4，日志位于 `diffusion_online/logs/swinl_train_gpu*.log`；单卡可直接运行 `OMP_NUM_THREADS=4 "$PY" diffusion_online/prepare_masks.py generate --scope train`。两个方式都跳过已经生成的兼容文件。

输入：`segmentation_model/mask2former_swinL/` 的配置和权重、VoD 图像及官方 train 信息文件。输出：`data/vod_radar_5frames/training/mask2former_swinL_t03/<frame>.npz`，其中 `soft_score` 为 0–255 的实例置信度图，`class_id` 为 0–8 的类别图。这里的分数是实例分数乘二值掩码，并非已校准的逐像素前景概率；默认实例阈值为 0.3。

当前在线检测的验证阶段还需要官方 val 分割图，额外生成 1,296 帧后才能通过试验脚本的掩码完整性检查：

```bash
OMP_NUM_THREADS=4 nohup "$PY" diffusion_online/prepare_masks.py generate --scope val > diffusion_online/swinl_val.log 2>&1 &
"$PY" diffusion_online/prepare_masks.py check --scope pilot
```

已有的单帧 Swin-L 实例 NPZ 可通过 `prepare_masks.py convert --source ... --output ...` 转成相同格式，用于局部检查。此前生成的 00544 和 02466 两帧已复制到新目录。

## 显存快速检查

下面的两条命令分别测量 Swin-L 单帧推理和当前在线 Diffusion 检测器的一次前向、反向。`02466` 已有可用的紧凑掩码，且属于试验训练集。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
OMP_NUM_THREADS=4 "$PY" diffusion_online/prepare_masks.py generate --limit 1
"$PY" diffusion_online/smoke_gpu.py --frame 02466
```

两条命令分别启动进程，输出的 `peak allocated/reserved` 不能相加作为训练时同卡运行分割的精确峰值；如果需要同卡在线分割，需要在同一进程中同时驻留 Swin-L 和检测器再测。多卡 DDP 中每卡仍需独立装载模型，显存不会合并。

## 在线训练

单卡：

```bash
nohup bash diffusion_online/run_pilot.sh > diffusion_online/pilot_1gpu.log 2>&1 &
```

两卡：

```bash
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 nohup bash diffusion_online/run_pilot_ddp.sh > diffusion_online/pilot_2gpu.log 2>&1 &
```

多卡命令中的 `--batch_size` 是**总 batch size**；脚本将其设为 GPU 数量，因此每卡 batch size 为 1。两种脚本都会先检查 CUDA、掩码完整性，再进行一次单卡检测损失反传检查，通过后才启动长时间训练。多卡使用 `torchrun` 和 `LOCAL_RANK` 为每个进程分配 GPU。

单卡输出位于 `output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion/online_diffusion_swinL_512x5/`；两卡输出的标签为 `online_diffusion_swinL_512x5_ddp2`。训练日志记录 `diffusion_generated`、`diffusion_mask_supported`、`diffusion_lidar_matched` 和 `diffusion_aux_loss`。这些结果属于小规模联调试验；与 RHGM 的 AP 对比仍需同样的训练帧、点数预算和训练时长。

生成点沿用来源雷达点的 RCS/Doppler/time 作为上下文，并用虚拟点标志区分；这些值不是新测得的雷达回波。未被分割支持的候选仍可生成点，其类别通道为零。
