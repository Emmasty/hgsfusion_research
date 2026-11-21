# 原始雷达 Query＋门控视觉残差

实现分支：`research/radar_query_gate`。专用配置为
`tools/cfgs/hgsfusion/hgsfusion_vod_radar_query_gate.yaml`。
它相对当前 RHGM-off 基础配置，仅增加 Reader 的 `RADAR_QUERY_VISUAL_RESIDUAL` 配置块。
上一轮 RSC Gate 改名、统一 4 步的改动仍是单独的既有工作区改动，本方案不再次调整其算法或采样设置。

## 前向路径

```text
ResNet 多尺度特征（复用，不再编码图像）
                      ↓ 投影位置附近每尺度 3×3 窗口
原始点 → 共享编码 31→32 → 雷达 Query → 36 个视觉 token 的交叉注意力
                  │                           ↓
                  └────────── 门控视觉残差相加、ReLU
                                              ↓
                                      实测点 Pillar max
                                              ↓
                          原有生成点池化与 Pillar 门控融合
                                              ↓
                                  雷达骨干、BEV 融合与检测
```

仅原始点（倒数第二类型标志 >0.5）查询图像。查询数等于 Reader 有效原始点数，
不受扩散 256 源锚点预算限制。没有新增点、没有复制记录，不改变实测记录计数。
生成点保持原有特征、质量加权和池化路径；实测特征变化可通过原有 Pillar 门控影响两类证据的最终融合。
所有采样按照 Reader 当前过滤后的实测点顺序对齐，不使用扩散源编号代替点行号。

邻域仅取原始雷达点，在逆增强后的原雷达坐标下分块 KNN；最多 8 邻居、距离不超过 1 m。
九维边特征为相对 XYZ、距离差、RCS 差、两种径向速度差、时间差、视线方向余弦。
边 MLP、masked mean/max 和支持统计构成 32 维邻域上下文；无邻居时上下文为零。
这些物理量是输入条件，不是 LiDAR 监督的回归输出；径向速度差不是完整三维运动差。

图像查询处理逆三维增强、相机标定、图像水平翻转、原图有效边界和 batch padding。
四级图像各采 9 个 token，64→32 通道投影，使用相对位置及尺度嵌入、4 头注意力。
参数独立于扩散去噪器。无有效投影时视觉残差为零。

```text
delta = tanh(output(context))
gate = sigmoid(MLP([radar_feature, local_context, image_context, support]))
enhanced = ReLU(radar_feature + sigmoid(gain_logit) * gate * delta)
```

当前默认配置新增 **21,569 个参数**。全局增益初始 0.1，逐通道门控初始 0.1；
输出投影为零初始化，初始输出与基础 Reader 一致。第一步主要训练输出投影，后续才出现非零 Q/K/V 梯度。
新增视觉残差独立 dropout 概率 0.1，不改变原扩散的图像 dropout。
初始化保护全局 Torch RNG；dropout 采用独立随机流，步数 buffer 随 checkpoint 保存。

## 损失与诊断

不新增类别或几何损失。检测损失、雷达占据损失可训练该模块；
扩散损失、图像占据损失、生成点质量损失不直接经过该模块。
CaDDN 总损失有数值为零的参数连接，确保 adapter-only 微调在空雷达 rank 上仍可反传。

日志和 TensorBoard 输出：`rqvr_raw_points`、`rqvr_valid_fraction`、`rqvr_active_fraction`、
`rqvr_gate_mean`、`rqvr_gain`、`rqvr_residual_ratio`。
最后一项为实测编码增强前后差值范数与基础特征范数之比。

整个网络仍通过原有扩散路径读取离线 mask。新增模块自身只接收图像特征和实测雷达，不读取 mask、LiDAR 或 GT。

## 微调与对照

新 checkpoint 使用本配置恢复；从旧 RHGM-off checkpoint 初始化，使用 `--pretrained_model`。
日志中未加载的参数应仅属于新增模块。新增模块含 dropout 状态，因此旧权重不能用严格 `--ckpt` 直接恢复新结构。

两个微调模式：

- `adapter`：仅训练新增模块。
- `reader_head`：训练 Reader（含新增模块）和检测头；基础配置没有新增模块时，可作为同预算对照。

微调模式固定其他模块的 BN/Dropout 状态，同时保留父模块 training 状态以计算原有损失。
RSC Gate 保持加载的 blend，不从第 0 轮重新预热。冻结骨干参数后，仍需反传经过骨干的输入梯度。
每个阶段用新运行目录、上一阶段权重初始化；不会自动复用旧实验优化器。

下列命令是使用模板，不代表已经运行；先替换 checkpoint，确认可用 GPU。

```bash
TRAIN_GPUS=1,2,3,4 TRAIN_PRETRAINED_MODEL=/实际路径/checkpoint_epoch_N.pth TRAIN_STAGE=adapter bash tools/research/run_radar_query_gate_finetune.sh
```

默认 3 轮、峰值 LR 0.0001、每轮验证。第二阶段设 `TRAIN_STAGE=reader_head`。
同预算对照使用基础配置：

```bash
TRAIN_GPUS=1,2,3,4 TRAIN_CFG=tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml TRAIN_PRETRAINED_MODEL=/home/zhangyan/code/hgsfusion-research/output/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm/rhgm_point_off_20261117-211201/ckpt/checkpoint_epoch_20.pth TRAIN_STAGE=reader_head bash tools/research/run_radar_query_gate_finetune.sh
```

完整训练入口为 `bash tools/research/run_radar_query_gate_full.sh`，沿用 25 轮流程。
两个入口均支持 `TRAIN_DRY_RUN=1`，只打印命令，不建输出目录、不使用 GPU。
微调脚本保存有效设置与关键源码快照；完整训练脚本也归档新增模块与配置。

## 验证边界

CPU 测试覆盖初始一致性、参数/RNG、注意力与邻域梯度、无效投影、增强/翻转、
生成点隔离、微调冻结策略、RSC 状态保持与空雷达损失连接。
尚未启动完整 GPU 训练、评估 AP 或测量真实 GPU 时间/显存。
