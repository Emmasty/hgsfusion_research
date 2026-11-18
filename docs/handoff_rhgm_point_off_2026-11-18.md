# 对话交接：在线语义探索、lite 基线与 RHGM 前景副本消融

更新时间：2026-11-18，Asia/Shanghai。本文整理本次长对话的背景、决策、代码事实、实验位置与未解决事项，供新对话直接接续。

## 1. 先读这些：当前任务和边界

- 仓库：`/home/zhangyan/code/hgsfusion-research`。
- 当前分支：`research/rhgm_point_off`。
- 当前 HEAD：`f8ea91eb6e96d0adc3abf6b1870ffe3c88937405`，也是对话中核定的 `research/lite_compute_dsm_improve` 基准提交。
- 用户当前已授权的网络改动：**只停止 RHGM 实测前景副本输入网络，其余部分一个地方都不要动。**
- 实际实现仅修改配置 `tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml`：

  ```diff
  -  ONLINE_FOREGROUND_FROM_RHGM: true
  +  ONLINE_FOREGROUND_FROM_RHGM: false
  ```

- 没有修改 Dataset、Reader、扩散、DSM、检测头、损失、优化器或训练脚本。
- 本次关闭的是 RHGM 缓存中的实测语义副本 `real_points`；**没有关闭扩散所用的离线 mask 图，也没有实现整个系统无离线 mask。**
- 用户曾在对话中切换分支。早期讨论和实现过的 `feature_enhance_fusion` 在线点语义方案不等于当前分支；不要因 IDE 打开旧日志而恢复旧代码。
- 用户非常关注基线、代码与指标对应关系。必须先确认分支、配置、manifest 和具体 epoch，不能将不同实验的结构或指标混用。

写本文之前的工作区状态：

```text
A  docs/lite_compute_dsm_improve_network.md
 M tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml
```

上述结构说明文档已经暂存；本次交接不改变它的内容或暂存状态。本文为新增文档，不自动提交。

## 2. 整段对话的研究脉络

1. 用户希望将离线 mask 替换为轻量在线语义，尽量形成端到端流程。
2. 讨论了复用图像特征、共享语义头、语义置信度、类别重叠、生成点最终位置重新查询语义等问题。
3. 发现 RHGM 实测前景副本与用户自己的扩散方法是两条需要区分的路径。用户要求明确 RHGM 到底贡献了什么。
4. 用户曾授权新增“来源专属适配器＋共享语义头”，同时保留原来的 DSM 改进和 XYZ 点集扩散。
5. 用户随后明确要求移除额外 source-aware DSM，以 `research/lite_compute_dsm_improve` 为基线，仅保留新增语义改进。当时恢复的是 Consistency DSM，不能因此推断删除了 `source_aware_pillar_encoder.py`。
6. 在线语义方案对应历史实验 `feature_enhance_full_20261116-223602`。它与当前 RHGM 关闭消融不是同一个实验。
7. 用户后来在当前基线分支开展最小消融：仅关闭 RHGM 实测前景副本，已启动训练。
8. 新实验早期出现约三倍慢速，已做源码、配置、数据路径和宿主机状态排查。慢速后来自行消失；原因尚未完全确定。

## 3. 基线与日志必须如何对应

### 3.1 lite 基线

- 分支：`research/lite_compute_dsm_improve`。
- 固定提交：`f8ea91eb6e96d0adc3abf6b1870ffe3c88937405`。
- 配置：`tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml`。
- 历史运行：
  `output/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm/state_consistency_dsm_full_20261110-185206/`。
- 日志：`train_20261110-185245.log`。
- **用户确认的 lite 最佳指标是 epoch 21，不能拿 epoch 19 当成 lite 最佳。**

| 区域 | Car | Pedestrian | Cyclist | mAP |
|---|---:|---:|---:|---:|
| Entire annotated area | 49.972918426426425 | 54.393501733186945 | 76.40446691395927 | 60.25696235785754 |
| Driving corridor area | 87.14718442726065 | 64.58662452964498 | 95.2356711650139 | 82.32316004063985 |

对应日志约 5354～5367 行。此前曾因为比较相同 epoch 而引用另一组数据，用户明确指出基线引用错误，已经纠正；新对话必须保留此纠正。

### 3.2 历史在线语义增强实验

- 运行：
  `output/cfgs/hgsfusion/hgsfusion_vod_feature_enhance_fusion/feature_enhance_full_20261116-223602/`。
- 配置名：`hgsfusion_vod_feature_enhance_fusion`。
- 日志包括：
  `train_20261116-223621.log`、`train_20261117-132953.log`、`train_20261117-205941.log`、`train_20261117-205942.log`。
- 用户多次引用的以下数据来自 `train_20261117-132953.log` 的 **epoch 19**，不代表已确认的完整运行最佳：

| 区域 | Car | Pedestrian | Cyclist | mAP |
|---|---:|---:|---:|---:|
| Entire annotated area | 49.363171509902806 | 52.774798071337884 | 73.48145668366382 | 58.53980875496817 |
| Driving corridor area | 80.89496364462295 | 59.5455305154479 | 87.15299984872756 | 75.8644980029328 |

相对 lite 最佳，全区域 mAP 低约 1.717 个点，走廊 mAP 低约 6.459 个点；由于 epoch、训练进度等不同，这不是严格单因素因果结论。

### 3.3 当前 RHGM 关闭实验

- 运行：
  `output/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm/rhgm_point_off_20261117-211201/`。
- 日志：`train_20261117-211219.log`。
- GPU：`1,2,3,4`，四卡，每卡 batch 1，总 batch 4。
- 25 epochs、AMP、固定随机种子、SyncBN；从 epoch 15 起每轮验证。
- 配置快照和 manifest 都在该运行目录中。
- **2026-11-18 本次交接读取时**，epoch 15 已验证，日志开始 epoch 16。后续必须重新读取，不能将此状态当作实时状态。

epoch 15 验证结果（日志约 4023～4036 行）：

| 区域 | Car | Pedestrian | Cyclist | mAP |
|---|---:|---:|---:|---:|
| Entire annotated area | 45.70668488980926 | 48.909650214851744 | 70.60778587353123 | 55.07470699273074 |
| Driving corridor area | 76.18046613978329 | 59.22700057191772 | 88.7297352802027 | 74.7124006639679 |

不能直接用此 epoch 15 与基线最佳 epoch 21 宣称最终下降；应补充同 epoch 或完整训练最佳比较。

## 4. 当前基线结构：详细说明另有文档

完整代码定位与张量维度见 [lite_compute_dsm_improve_network.md](lite_compute_dsm_improve_network.md)，约 414 行。它描述固定提交中的**含 RHGM 前景副本基线**，不会因当前配置修改自动变成无副本结构说明。

必要概览：

```text
图像 → ResNet101 多尺度特征 ──→ 在线 XYZ 点集扩散的图像条件
                       └──→ F2V → 图像 BEV ──────────┐
原始雷达 → 在线扩散生成点 → 共享 Reader → 雷达 BEV → Consistency DSM
                                                  ↓
                                      BEV 拼接＋SE → AnchorHeadSingle
```

- 原始基线的 Dataset 还追加 RHGM 实测前景副本；当前消融取消此追加。
- 图像实际尺寸 `1216×1936`；ResNet101 四级通道 `256/512/1024/2048`，各压缩为 64。
- `USE_DEPTH=false`，当前不使用深度分类头及对应深度监督；不等于不使用图像。
- XYZ 扩散：最多 256 个源锚点、每源 4 点；训练 4 步、评估 8 步 DDIM，低噪声阶段有状态相关图像采样校正；不是简单沿相机射线只预测深度。
- LiDAR 局部点集是训练监督，推理不输入 LiDAR teacher。
- 当前基线生成坐标保留检测梯度路径；不要套用历史在线语义实验的坐标 detach 策略。
- Reader：统一 31 维输入，`Linear→LayerNorm→ReLU` 输出 32 维，实测和生成证据分别池化、门控残差融合。
- 雷达稀疏骨干与 FPN 实际输出 `[B,128,320,320]`；图像 BEV 同为 `[B,128,320,320]`。
- Consistency DSM 使用图像/雷达占据概率与原始实测雷达局部支持；支持核当前固定 `5×5`。
- 融合输出 `[B,256,320,320]`，进入 anchor 检测头。
- `source_aware_pillar_encoder.py` 是保留的 Reader，不是用户要求移除的额外 source-aware DSM。

## 5. RHGM 实测前景副本到底是什么

主要代码：

- 生成缓存：`hybrid_pts/hybrid_radar_pts_vod.py`。
- 读取：`pcdet/datasets/kitti/vod_dataset.py:get_virtual_point/get_online_input_points`。
- 编码：`pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py`。

原始雷达点投影到图像 mask 内时，离线缓存保留它的相同 XYZ、相同雷达属性，并附加类别 one-hot。Dataset 将这份记录追加为副本，原始点仍保留。

17 列（不含 batch 索引）布局：

```text
XYZ 3 + 雷达属性 4 + 类别槽 8 + 类型标志 2
原始点标志：[1,1]
实测前景副本：[0,0]
在线生成点：[0,1]
```

Reader 的实测输入映射：

- 原始点语义槽强制归零，不把 Dataset 的占位 1 当作类别。
- 前景副本的 8 类 one-hot 写入 31 维特征的 `[19:27]`。
- 第 27 维写 1 表示存在前景语义，**不是分割置信度 100%**。
- 原始点与副本共享编码器，但类别和类型不同，编码特征会不同。
- 实测分支通过逐通道 `amax` 聚合，不是相加，因此重复点不会自动令特征翻倍。
- 副本增加 `real_count`，其 `log1p` 参与 68 维 Pillar 门控输入，也会影响生成证据接纳程度。
- 相同位置副本本身不增加新的 Pillar 空间覆盖。
- 扩散锚点和邻域仅从倒数第二标志 `>0.5` 的原始点中取，副本不会直接变成第二个扩散源。
- Consistency DSM 的原始观测支持图也只用该原始点标志，副本不会直接重复增加支持。
- 副本没有独立语义分类损失；检测和占据监督训练后续网络如何利用它，不能反向修正离线分割器。
- 缓存读取的是前 15 维，即 `XYZ3＋属性4＋语义8`，此路径没有保留原始分割置信度。

类别重叠问题必须区分两套实现：

- RHGM 原始脚本用 `argmax(valid.float())` 选第一个命中的 mask，不保证选置信度最大的类别。
- `diffusion_online/prepare_masks.py` 为扩散准备的 mask 图有自己的重叠处理，按量化后的实例分数处理，不能混同为 RHGM 的第一命中规则。

## 6. 关闭开关后逐段输入输出与隐含差异

### 6.1 直接变化

`vod_dataset.py:get_online_input_points` 在 False 路径直接返回 `N×17` 原始点，不再调用 `get_virtual_point`，也不追加缓存 `real_points`。

后续接口维度保持：

```text
原始雷达 N×7
  → Dataset N×17
  → collate 添加 batch 索引，ΣN×18
  → OnlineRadarDiffusion 追加在线生成点，仍为 18 列
  → 每帧去除 batch 索引后交给 Reader，仍为 17 列
  → 统一映射 31 维，编码 32 维
```

以下配置故意保持原样：

- `ONLINE_DIFFUSION: true`：仍在线生成扩散点。
- `USE_VIRTUAL_POINTS: true`：`__getitem__` 中在线分支优先，不会退回离线虚拟点路径。
- `INCLUDE_FOREGROUND: true`：Reader 仍具备副本识别能力，但数据入口没有副本；不需要再改网络配置。
- `ONLINE_MASK_DIR`：仍加载扩散用 mask 图。

### 6.2 精度差异：已确认，尚未修复

True 路径使用 `dtype=raw.dtype`，实际为 float64；False 路径写死 `np.float32`。

原因：`get_lidar()` 用 float32 读文件，随后与 Python 整数列表 `means/stds` 做 NumPy 运算，实际提升为 float64。

两者在 `pcdet/models/__init__.py:load_data_to_gpu` 都会 `.float().cuda()`，但此前的 FOV 判断、部分增强的计算精度可能不同。因此“只删副本，其余运行轨迹完全一致”并不成立。

用户当前只要求检查此事，**没有因此另改 dtype 或随机处理代码**。后续若做严格消融对齐，需要先明确目标，不能自行扩展修改。

### 6.3 shuffle 与随机状态差异：已确认

`pcdet/datasets/processor/data_processor.py:shuffle_points` 调用：

```python
np.random.permutation(points.shape[0])
```

点数从 `N+F` 变成 `N` 后，同种子下原始点排列与后续 NumPy RNG 状态都会不同，可能影响后续样本增强。扩散抽取锚点所用的点顺序也会不同，实际锚点和生成几何可能变化；预算与算法没有变化。

### 6.4 用真实帧做过的只读检查

抽取并执行实际 Dataset 方法、CPU Reader，使用帧 00544、00545、00546，未经过完整增强与 FOV 流程：

| 帧 | True 输入 | False 输入 | 两侧实测 Pillar 数 |
|---|---|---|---|
| 00544 | 421×17，float64 | 326×17，float32 | 均 184 |
| 00545 | 759×17，float64 | 607×17，float32 | 均 318 |
| 00546 | 1151×17，float64 | 915×17，float32 | 均 457 |

- 增强前两侧原始记录转换成 float32 后完全一致。
- 原始类型标志仍为 `[1,1]`，没有误入生成点分支。
- 上述三帧 CPU Reader 的 Pillar 坐标完全一致。
- shuffle 后的原始点顺序与下一次 NumPy 随机值均不同。
- 另外用空点、单点、多点验证了 False 返回 17 列、原始属性保留，且不会读取 RHGM 点缓存。
- 这些检查不是完整 GPU 训练 A/B 性能测试，不能据此断言所有帧、增强后几何或运行时间完全一致。

### 6.5 启动脚本的另一处直接分支

`tools/research/run_s1_quality_full.sh` 在开关为 False 时跳过 `assert_backend_matches` 与 `check_foreground_files`，改为检查 Reader 几何质量头开启。

这导致 manifest 不包含 `backend_contract`，并少归档约 12 个参考文件。该检查在启动阶段独立 Python 进程中执行，不会修改正式训练进程的网络或每步计算。

## 7. 训练速度异常：已知事实与未知原因

### 7.1 日志证据

- 新运行开始阶段稳定约 `6.8 秒/步`，而 lite 历史基线约 `2.3 秒/步`，异常是真实的。
- 慢速阶段 Data time 约 0.12 秒，日志 Forward time 约 6.7 秒。单纯数据等待不足以解释额外约 4.5 秒。
- `tools/train_utils/train_utils.py` 中 Forward time 计时包含前向、反向与优化器步骤；不能将它直接当作纯前向耗时。
- 2026-11-17 23:18:44，第 1100 步当前 Batch time 降到 2.03 秒。
- 23:20:29，第 1150 步为 2.24 秒；23:22:15，第 1200 步为 2.13 秒。
- 第 1100～1200 步墙钟约 210 秒，即约 2.10 秒/步，说明恢复并非只是一条日志偶然偏快。
- 后续 epoch 15 全轮约 48 分 57 秒，平均 Batch time 约 2.29 秒，已接近原基线。
- `2.03(6.75)` 的括号内是累计平均，不能把累计平均误当成当前速度。

### 7.2 源码与配置比对

对照旧 lite manifest 记录的 61 个文件，当前 60 个哈希相同，唯一变化是本次 YAML。旧、新运行配置快照的解析结果也只有 `ONLINE_FOREGROUND_FROM_RHGM` 不同。

这说明没有发现扩散预算、模型结构或训练循环额外变重的修改；不代表输入数据差异绝不影响性能。

### 7.3 历史宿主机只读检查

检查当时（11 月 17 日晚）：GPU 1～4 各一个属于本次训练的进程；没有观察到其他训练进程同时占卡。GPU 3 温度约 86°C，软件热降频标志 Active，其余卡状态不同。

热降频可能拖慢同步训练，但**尚未证明它足以解释三倍慢速**；不能把当时没有其他进程等同于整个慢速期间都没有资源争用。

### 7.4 尚未解决

- 前约 1000 步慢速的根因没有完成性能归因。
- dtype、shuffle/RNG 差异已确认，但没有证据证明它们导致三倍慢速。
- 不应在新对话中将“环境原因”“热降频”或“False 导致慢速”写成已经证实的结论。
- 没有为排查速度重启训练、修改网络、修改 GPU 设置或启动另一套 GPU 性能实验。

## 8. 训练与评估操作记录

当前新实验的从头训练命令（项目根目录）：

```bash
TRAIN_GPUS=1,2,3,4 TRAIN_TAG="rhgm_point_off_$(date +%Y%m%d-%H%M%S)" TRAIN_RESUME_CKPT="" bash tools/research/run_state_consistency_dsm_full.sh
```

脚本链：

```text
run_state_consistency_dsm_full.sh
  → 固定 TRAIN_CFG=hgsfusion_vod_consistency_dsm.yaml
  → run_s1_quality_full.sh
  → torch.distributed.run，4 卡、25 epochs、总 batch 4
```

如需恢复当前实验，沿用已有脚本和 tag，显式指定实际存在的权重：

```bash
CKPT="/实际存在的/checkpoint_epoch_N.pth"
TRAIN_GPUS=1,2,3,4 TRAIN_TAG=rhgm_point_off_20261117-211201 TRAIN_RESUME_CKPT="$CKPT" bash tools/research/run_state_consistency_dsm_full.sh
```

这是恢复模板，不表示应立即停止或恢复正在运行的实验。

历史命令问题：用户曾把 `\` 放在同一行变量前或把变量名换行，导致 `TRAIN_TAG=...: command not found`。优先给单行环境变量命令；多行时反斜杠必须位于行尾且后面无其他字符。

历史 DSM 支持核对照：讨论过用同一 checkpoint 推理对比固定 `5×5` 与 `7×7`，通过 `--set MODEL.FusionVFE.RadarOccupancy.CONSISTENCY_DSM.SUPPORT_KERNEL 5/7` 覆盖。先做推理敏感性检查不等于重新训练后效果；不要宣称 7×7 已验证更好或一定损失小目标。`--set` 消费后续参数，应放命令末尾。具体配置和权重先确认存在，不能复制旧 feature 分支路径到当前分支。

## 9. 历史在线语义、mask 与 depth 讨论的保留结论

这些内容帮助理解研究动机，**不是当前分支新增功能**。

### 9.1 历史在线点语义方案

讨论并曾实现过：原始雷达、候选点、生成点各自用轻量来源适配器，再接共享语义预测头。对最终生成位置重新采样图像语义，防止将源点类别不加检查地复制到新位置。

历史 feature 实验的设计包括：

- 三个来源适配器、图像局部窗口采样、来源嵌入，共享四分类（背景、Car、Pedestrian、Cyclist）。
- 使用 3D GT 框生成弱点语义标签，包含内框比例、边界忽略、背景权重和生成点几何可靠性筛选。
- 语义损失权重 0.2，实测/候选/生成权重 1/0.25/0.25。
- 对图像特征与几何作 detach，限制语义错误对生成器的反向污染。
- 当时取消了离线 mask/前景缓存依赖；这条历史路径与本次仅关闭 RHGM 副本不同。
- 不能把此前报告的测试通过状态当作当前分支已经重新验证。

### 9.2 分割头与向量不是互斥方案

- mask 提供显式位置、类别与置信度；可在投影处采样概率及中间特征，形成逐点语义＋位置向量。
- 可以复用 ResNet 图像特征和分割头，但“加一个头”不自动获得可靠语义，需兼容预训练权重与类别、监督或蒸馏。
- 只用 3D 框弱标签与密集像素分割监督不等价，遮挡、边界及远处小目标是风险。
- VOC 的 person/bicycle 与 VoD 的 Cyclist 不是直接一一对应。
- 共享语义头与 Swin-L 离线分割的实际 VoD 差距，不能由通用分割 benchmark 直接换算。
- softmax 概率不是天然校准后的可靠置信度。

曾查询的主要文献/官方资料：

- [PointPainting](https://openaccess.thecvf.com/content_CVPR_2020/papers/Vora_PointPainting_Sequential_Fusion_for_3D_Object_Detection_CVPR_2020_paper.pdf)
- [DeepFusion](https://openaccess.thecvf.com/content/CVPR2022/html/Li_DeepFusion_Lidar-Camera_Deep_Fusion_for_Multi-Modal_3D_Object_Detection_CVPR_2022_paper.html)
- [2DPASS](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/755_ECCV_2022_paper.php)
- [Mask2Former 官方模型表](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md)
- [Torchvision DeepLabV3 ResNet101](https://pytorch.org/hub/pytorch_vision_deeplabv3_resnet101/)
- [概率校准研究](https://proceedings.mlr.press/v70/guo17a.html)

### 9.3 历史 USE_DEPTH=true

早期配置曾用图像深度分类分布与特征相乘构造视锥，再经 F2V 投影；训练时使用 LiDAR 稀疏深度监督。该图像深度头与扩散状态的几何监督不是同一个任务，也不自动替换离线 mask。

当前 lite 基线 `USE_DEPTH=false`，保留 ResNet 多尺度图像特征、图像 BEV 和扩散图像条件。不要仅将这个开关打开就宣称恢复一个兼容 VOC 语义分割的预训练头：语义类别数、深度类别数和最后层权重并不相同。

### 9.4 讨论过但当前未实施的其他改进

包括 Car 内边界标签策略、框内相对位置辅助任务、将可靠生成点纳入 DSM 支持、多尺度/类别自适应支持核、Reader 语义与物理通道分组、新 Pillar 的覆盖先验、体素或 FPS 锚点均匀化、类别尺度相关偏移和后期梯度打通。它们是方案讨论，不能写成当前代码已有改动。

## 10. 历史故障与新对话接续建议

- 历史 feature 训练在 epoch 16 保存权重后，验证阶段曾在 F2V 的 `F.conv3d` 报 `Unable to find a valid cuDNN algorithm`；DDP `ChildFailedError` 是后续表现。
- 当时怀疑验证 FP32 大体积计算与 cuDNN 工作空间有关，未证明唯一原因，也没有按此修改代码。不要误记为已修复。
- 权重在验证前保存，因此可从 epoch 16 恢复；用户后续确实恢复过历史 feature 实验。
- 本地可用研究 Python：`/home/zhangyan/.conda/envs/hgsfusion/bin/python`；系统 Python 曾缺 PyYAML。
- 沙箱内 `nvidia-smi` 无法连接驱动，不能据此报告宿主机 GPU 驱动损坏；获批后宿主机查询成功。
- IDE 打开的日志可以来自其他分支或历史运行，不能据此判定当前网络结构。

新对话接续时：

1. 先读本文、`git status`、当前配置，再按需要读详细网络文档和 manifest。
2. 若用户要求指标分析，重新提取 RHGM 关闭实验的最新 epoch 数据，与 lite 相同 epoch 及各自最佳分开比较。
3. 若用户要求继续速度诊断，应做能够区分数据拷贝、图像分支、扩散、Reader、BEV 与反向/DDP 等环节的性能测量，不能继续只凭总步时猜测。
4. 若用户要求严格单因素对齐，明确已知 dtype 和 RNG 差异；当前尚未为此修复代码。
5. 保持“只关闭前景副本”的既定范围，不自行重新引入在线语义头、修改扩散预算或切换 DSM。
