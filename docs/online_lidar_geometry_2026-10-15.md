# LiDAR 残差扩散、射线约束与来源上下文融合

实现日期：2026-10-15。代码基于 `c07294f` 修改。旧配置和实验输出保留；新配置为
`tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_lidar_geometry.yaml`。
本次未启动正式训练、优化器更新、分割或完整检测评测。

## 生成与监督

- `X0_TARGET: lidar_depth_residual`：`x0 = (LiDAR camera-Z - prior camera-Z) / 2 m`。
  仅对有效训练深度配对做加噪及 noise MSE；没有标签的候选不以零深度或代理残差补标签。
  另保留采样输出的加权 smooth-L1 深度损失。
- 2026-10-15 的已完成实验冻结了 pilot 编码器。2026-10-16 起，本配置显式开启
  `TRAIN_CONDITION_ENCODER: True`，让图像编码、条件 MLP 和深度参考头随 LiDAR 监督共同学习；
  pilot 权重仍用于初始化。64 维特征和深度参考头的标量输出均保留梯度，后者只是可学习
  条件，不作为 `x0`，不增加代理监督损失。未匹配候选仍没有伪造标签。
- 开关缺省为 False，旧配置继续冻结基础预测器。开启时要求
  `X0_TARGET: lidar_depth_residual`，避免旧代理目标随教师更新而漂移。外层 `no_grad()`
  仍在推理时生效；权重键和形状不变，可严格加载旧模型权重。
- 半径 2 px 匹配，局部有效深度跨度超过 2 m 的区域不监督；按像素距离加权，
  同一 LiDAR 像素被多候选复用时除以复用数。此规则降低部分歧义，不能证明同物体关联。
- 新模式采样输出用物理深度残差直接裁剪，不再套 `tanh`，避免监督目标与输出映射不一致。
  推理从噪声采样，只读取雷达、图像、分割与标定，不访问 LiDAR 深度图。

## 相机射线与雷达约束

- 以 `P2[:, :3]` 与 `P2[:, 3]` 恢复投影中心及射线。支持 KITTI 校正针孔矩阵，
  显式检查投影矩阵第三行为 `[0,0,1,0]`，包含外参、投影平移及数据增强的坐标关系。
- 沿候选射线的相机 Z 调整同时受两项约束：相对初始候选的三维位移不超过 3 m；
  相对来源锚点的雷达距离差不超过 `RADAR_RANGE_TOLERANCE_M=2 m`。
  选择包含初始候选的连续可行射线区间，并保持相机 Z 为正。
  2 m 是可调的物体延展/关联容许量，不是标定后的雷达测量标准差。
- 每来源先采样 8 个球坐标候选，再保留最多 4 个。用有限幅度的分割支持、类别一致性
  和像素曝光质量作软排序；每来源的首个雷达候选不参与图像竞争，mask=0 不禁用生成。
  当前是启发式候选方向选择，没有学习二维射线偏移，也未声称能修复所有错物体关联。
- `geometry_score` 改为相对来源的距离一致性先验，不再以“深度修正越小越可信”为定义。
  它和学习到的 attention confidence 均不是校准后的误差概率或扩散方差。

## 属性处理

- `VIRTUAL_ATTRIBUTE_MODE: source_context` 时，虚拟点 RCS 字段置零作为占位；
  来源 RCS 保存在 `anchor_attributes`，由真实来源 token 传递给候选。
  没有套用接收功率的距离四次方衰减来伪造新表面的 RCS。
- 对当前扫描、生成方向变化不超过 10° 的候选，分别对相对/补偿径向速度采用
  最小范数（未观测切向分量为零）近似：`v_j = v_i * dot(u_i, u_j)`。
  这两个标量投影不是恢复出的完整物体/自车速度，默认可信度上限为 0.25。
- 历史扫描在缺少原采集视线和位姿变换时不生成 Doppler 估计，数值占位为零、可信度为零；
  原始来源速度仍在真实 token 中可用。当前没有实现同物体多回波速度拟合。
- `time` 保留为来源扫描编号；另有 `source_scan_id` 和 `target_scan_id=0` 元数据。
  新目标是当前关键帧表面；此标记本身不执行动态目标运动补偿。

## 融合

- `REAL_POINTS_ONLY: True`：雷达 PillarNet 只读取真实点；生成点保留在 batch 供稀疏融合使用。
  这样拒绝生成候选时，其影响不会预先经雷达 backbone 混入基础特征。
- 候选编码同时使用真实来源 token、候选位置的雷达特征、图像特征、几何及带可信度的
  Doppler 估计。原始 RCS 和来源速度仍是上下文。
- 生成 logits 减去每来源候选数的对数，避免相同假设仅因整体重复采样而增加相对真实点的权重。
  保留真实点 attention 选项，去掉残差投影 bias，候选落点不重复乘 confidence。
  每来源残差在锚点和候选位置各分配一半；散射质量也采用对应 attention 权重。
- 双线性 BEV 散射使位置变化具有分段连续梯度。重复完全相同候选的数值不变性覆盖到最终散射。
- 基础雷达路径独立保留，图像路径稠密且可学习门控；不再将真实点邻域外的雷达贡献封顶为 5%。
  候选图像特征根据曝光质量衰减。当前质量指标仍较简单，未实现完整模糊/遮挡可靠性估计。

新增诊断包含 LiDAR 可配对、歧义、越界、有效监督质量、Doppler 可估计数量，以及
`fusion_real_attention_mean`、`fusion_generated_confidence_mean`、
`fusion_sparse_to_base_norm`、`fusion_attention_gain`。融合标量写入训练 TensorBoard。

## 已运行验证

CPU PyTorch 1.13 环境：`/home/zhangyan/.conda/envs/hgsfusion/bin/python`。
GPU 在本执行环境不可用，尚未验证完整 CUDA/spconv 检测器、DDP 或 AMP。

AMP 生命周期另已修正：整次训练共用 GradScaler，跨 epoch 不重置；时间触发的
`latest_model` 和按轮次 checkpoint 均保存 `scaler_state`，显式/自动续训均恢复。
旧 checkpoint 缺少状态时记录日志并保留配置的初始 scale；FP32 加载不恢复 AMP 状态。
`tests/test_amp_scaler_lifecycle.py` 的 5 项 CPU 检查覆盖生命周期和真实 scaler 状态序列化，
其中训练循环使用 CPU scaler 替身，未验证实际 CUDA 溢出或多卡同步行为。

```bash
/home/zhangyan/.conda/envs/hgsfusion/bin/python -m unittest discover -s tests -p 'test_online_lidar_geometry.py' -v
```

自动检查覆盖：平移投影矩阵的射线重投影、距离/位移边界、稀疏与歧义 LiDAR 标签、
重复监督权重、Doppler 假设及历史扫描不可用、无 mask 候选保留、真实 LiDAR 残差 x0、
无匹配零辅助损失、推理不读 LiDAR且逐帧确定、翻转/旋转/缩放一致性、生成与融合联合反向、
散射位置梯度、重复候选贡献不变性、旧配置的结构与属性继承。

2026-10-16 补充检查：分别仅用 noise MSE 或采样深度损失反向，确认图像编码、条件 MLP、
深度参考头及去噪器均收到有限且非零的梯度，并验证一次 CPU 优化步骤确实更新三部分基础
预测器权重；无标签时辅助损失与编码器梯度仍为零。相同权重下，冻结/可训练开关的推理
输出完全相同，且不读 LiDAR。几何/融合测试现为 13 项。
训练日志及 TensorBoard 新增 `grad_condition_encoder_norm_preclip`、
`grad_condition_encoder_none` 和 `grad_condition_encoder_param_tensors`，与去噪器诊断同频记录。
保留的 `IMAGE_DROPOUT=0.15` 会随机移除生成器图像条件；这些批次中图像卷积的 4 个参数
张量可以没有局部梯度，是条件丢弃的预期行为，不能直接判定编码器仍被冻结。

另外在官方 train 的 00544、01487、07496 上用真实雷达、图像、掩码、标定及训练 LiDAR
执行生成器前后向（随机种子 2026，未作优化器更新）：

| 帧 | 输入真实点 | 生成点 | 有效监督候选 | 可配对候选 | 越出残差/距离界限 | 去噪器梯度范数 | 最大投影漂移/px |
|---|---:|---:|---:|---:|---:|---:|---:|
| 00544 | 176 | 673 | 56 | 122 | 61 | 0.249 | 0.000245 |
| 01487 | 765 | 983 | 54 | 156 | 102 | 0.299 | 0.000245 |
| 07496 | 816 | 1004 | 65 | 190 | 125 | 0.572 | 0.000367 |

这些仅证明几何、损失与梯度链路可运行，不代表深度改善或检测 AP。
筛选后监督仍稀疏，且不少配对超出物理区间；正式实验需监控按类别/距离划分的拒绝率，
不能只报告幸存候选误差，也不能直接增大阈值以增加配对。

## 实验使用与消融

新配置改变融合输入维度与残差参数，新实验应重新训练检测器；不要用旧完整 detector
checkpoint 续训后假装是同架构。配置中的 pilot checkpoint 仅用于编码器/去噪器初始化。
解冻条件编码器还会改变优化器参数组，旧冻结实验的 optimizer state 不应直接用于续训。
新实验使用独立 `extra_tag`，避免训练脚本从原实验目录自动恢复。需要复查原冻结设置时，
在命令末尾添加 `--set MODEL.FusionVFE.OnlineDiffusion.TRAIN_CONDITION_ENCODER False`。
旧 `hgsfusion_vod_online_diffusion_source_fusion.yaml` 缺省参数仍走旧模式。

下面仅提供未来正式训练命令，本次没有执行。输入为 5139 帧 train，验证为 1296 帧 val，
输出为新配置目录下的日志、TensorBoard 与 checkpoint；总 batch 4，每卡 1。

```bash
python tools/research/prepare_ckpt_dir.py \
  --dataset hgsfusion_vod_online_diffusion_lidar_geometry \
  --tag lidar_geometry_trainable_condition
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/scripts/dist_train.sh 4 \
  --cfg_file tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_lidar_geometry.yaml \
  --batch_size 4 --workers 2 --sync_bn --use_amp --fix_random_seed \
  --max_ckpt_save_num 30 --extra_tag lidar_geometry_trainable_condition
```

不要把所有开关一起变化的结果作为各组件消融结论。建议另用独立标签按以下顺序比较：

1. 旧来源融合配置，固定种子对照。
2. 在新配置上只保留 LiDAR 监督：关闭 `RAY_CONSTRAINTS`、设 `RAY_PROPOSAL_FACTOR=1`、
   `VIRTUAL_ATTRIBUTE_MODE=inherit`、`REAL_POINTS_ONLY=False`，以及关闭
   `USE_SOURCE_CONTEXT/NORMALIZE_SOURCE_MASS/BILINEAR_SCATTER/RETAIN_RADAR_PATH`。
   此项包含 LiDAR 可靠配对权重及物理残差裁剪的改变。
3. 加射线约束/软方向选择，仍保留原融合。
4. 再加属性上下文与真实雷达路径、来源归一化及可微散射；必要时继续拆分开关。

后续更有价值的扩展是学习图像方向关联和误差置信度，以及在同物体关联可靠时拟合多回波速度。
不同候选射线之间的空间离散度不能直接作为扩散深度不确定性。
