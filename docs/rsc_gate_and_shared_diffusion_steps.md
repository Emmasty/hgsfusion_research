# RSC Gate 命名与扩散采样步数统一

本次修改基于 `research/radar_query_gate` 的 RHGM-off 配置。
历史运行目录、配置快照、日志和固定提交的网络说明保持原样。

## 原始 DSM 与当前模块

原始 HGSFusion DSM 在当前 MUL 路径中，使用雷达 BEV 占据概率直接调制图像：

```text
F_image_out = F_image * P_radar
```

当前改进模块命名为 **RadarSupportedConsensusGate（RSC Gate）**：

- 增加图像 BEV 占据预测，与雷达占据预测构造有符号共识 C。
- 原始雷达测量构造局部支持 S；不把前景副本、生成点重复当作观测。
- 使用 `G_res = 1 + alpha * S * C`，通过 blend 从旧乘法门控过渡。
- 图像与雷达占据预测分别使用 GT 框 XY 足迹监督；图像不模仿雷达伪标签。

本次只调整命名、配置入口和实验记录，不改变上述计算、损失和预热日程。

新实现：`pcdet/models/backbones_3d/vfe/radar_supported_consensus_gate.py`。
源配置仍使用 `tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml`，保留启动入口：

```yaml
MODEL:
  FusionVFE:
    RadarOccupancy:
      RSC_GATE:
        ENABLED: true
        ALPHA: 0.25
        SUPPORT_FLOOR: 0.25
        SUPPORT_KERNEL: 5
        IMAGE_LOSS_WEIGHT: 0.25
        WARMUP_EPOCHS: 2.0
        TRANSITION_EPOCHS: 3.0
        LOG_INTERVAL: 50
```

旧 `CONSISTENCY_DSM` 配置名与 `ConsistencyDSM` 导入名继续兼容；新旧配置键不能同时出现。
模型内部保留 `consistency_dsm.*` checkpoint 参数前缀，通过 `rsc_gate` 属性访问，避免旧权重丢失或参数重复注册。
既有 `dsm_*` 诊断指标键也保留，便于沿用分析工具。

## 统一 DDIM 采样预算

当前源配置改为单一参数：

```yaml
MODEL:
  FusionVFE:
    OnlineDiffusion:
      STEPS: 4
```

它同时控制训练期间生成点的 DDIM 迭代数、评估/推理期间的 DDIM 迭代数。
需要统一为 8 步时，只修改 `STEPS: 8`；不能再同时提供旧的 `STEPS_TRAIN/STEPS_EVAL`。

历史配置仍可使用两个旧参数，原来的训练 4 步、评估 8 步行为保持可复现。
100 个噪声表时间步、训练随机时间步的噪声回归、LiDAR 教师和点集损失不变。
低噪声图像状态刷新仍可能在同一个 DDIM 步内再次调用去噪器；4 步生成采样最多对应 6 次去噪器调用，另有训练噪声监督调用。

本次选择 4/4 以保持既有训练预算。评估从 8 步变为 4 步会改变生成几何与检测结果，不能把历史 8 步 AP 当作当前 4 步 AP。
门控改名本身保持旧参数键和计算等价；统一采样步数不代表已经验证精度提升。

## 启动与归档

`run_state_consistency_dsm_full.sh` 保留入口，默认新运行 tag 前缀改为 `radar_supported_consensus_full`。
新 manifest 记录 `gate_type`、`rsc_gate`、训练/评估采样步数，并归档新实现文件。
后端检查显式记录当前配置相对历史 state 配置的输入开关和采样步数变化，不再声称只有 DSM 不同。
未启动新训练，也未更改正在运行进程已加载的配置。
