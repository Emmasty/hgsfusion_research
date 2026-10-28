# Reader 连续几何质量 BCE（2026-10-24）

本版以上次共享 Reader＋原 HGSFusion DSM/SE 全量实验为基础，将 Reader 质量头的训练目标从硬二分类改成连续几何质量。这里的几何误差仍是**相机坐标系 Z 深度误差**，不是三维欧氏距离或完整检测贡献。

同日追加：主入口移除了小样本扩散权重，并曾启用图像深度分布监督，详见 [10月24日实验](run_scratch_image_depth_2026-10-24.md)。2026-10-27当前主配置已关闭图像深度分支；随机初始化、参考头与本文连续Reader质量监督均保留，见[当前控制实验](run_no_image_depth_2026-10-27.md)。下面的公式描述 Reader 质量项。

## 目标与损失

```text
e = abs(Z_generated - Z_teacher)                      # metres, detached
y = exp(-0.5 * (e / TARGET_SIGMA_M)^2)                # sigma = 0.5 m
q = sigmoid(quality_head(detach(generated_evidence)))
BCE = binary_cross_entropy_with_logits(logit, y)
```

| e / m | y |
|---|---|
| 0 | 1 |
| 0.1 | 0.9802 |
| 0.49 | 0.6187 |
| 0.5 | 0.6065 |
| 0.51 | 0.5944 |
| 1.0 | 0.1353 |

q 学习的是连续几何质量分数，不再解释为“误差小于 0.5 m 的概率”。TARGET_SIGMA_M 与 diffusion 的 DEPTH_LOSS_BETA 是两个独立参数；此次没有改变深度损失。

直接 LiDAR、S1 reachable6、局部三维表面教师均使用上述连续标签。仍分别使用各自教师产生的 Z 目标，不混合目标来源。每帧损失保留：

```text
L_direct  = sum(w_direct * BCE_direct) / sum(w_direct)
L_S1      = sum(w_S1 * BCE_S1) / N_S1
L_surface = sum(w_surface * BCE_surface) / N_surface
L_quality = 0.1 * frame_mean(L_direct + c_S1 * L_S1 + c_surface * L_surface)
```

无直接样本时直接项为零，其他空项也为零。c_S1 仍为最高 0.25 的 100 次成功更新预热；c_surface 仍使用原导出的表面系数（最高 0.25，500 次成功更新预热）；最终表面质量项总系数最高 0.025。教师置信权重与支持预算保持原样。

表面教师原来用 `e ± 2σ_teacher` 是否跨越 0.5 m 来忽略不确定二分类标签。连续模式下取消这条边界忽略规则，所有有效表面教师样本按原权重参与。表面拟合、深度不确定性上限、射线可达性等有效性检查仍然生效。这里的 σ_teacher 与 TARGET_SIGMA_M 含义不同。

这只可能增加**质量头**接收的表面标签；不会增加 LiDAR 匹配数或改变 diffusion 几何监督覆盖。缺失教师仍被忽略，不当负例。

## 推理与梯度

质量头和权重的使用方式保持：`w = stop_gradient(q) * geometry_score / K_source`，生成特征加权后做 max pooling，随后经过可训练 Pillar 残差门控。

质量头输入和标签均 detach，质量 BCE 只训练质量头；检测损失继续训练共享编码器、Pillar 门控和生成几何，不反传到独立质量头。推理不读取 LiDAR，不进行质量硬阈值过滤。网络参数名称和形状没有变化，同一组权重在两种标签模式下的推理输出完全一致。

旧配置缺少 TARGET_TYPE 时仍为 hard，以便复现旧实验。当前主配置显式开启：

```yaml
GEOMETRY_QUALITY:
  ENABLED: true
  TARGET_TYPE: gaussian
  TARGET_SIGMA_M: 0.5
  DEPTH_TOLERANCE_M: 0.5  # 连续模式只用于误差达标比例统计
  LOSS_WEIGHT: 0.1
```

## TensorBoard

新增直接教师样本上的未加权统计：

- `reader_quality_target_mean`：连续目标均值。
- `reader_quality_target_mse`、`reader_quality_target_mae`：q 与连续目标的偏差。

保留 `reader_quality_positive_fraction`，它仅表示直接监督样本中实际深度误差 < 0.5 m 的比例，不参与连续模式的标签或筛点。保留质量损失、各教师 BCE/计数、预测均值。连续模式不记录二分类 accuracy/Brier；旧 hard 模式保留原统计。

软标签 BCE 的最优损失通常不为零，不能直接用 BCE 数值与上次硬标签实验比较质量优劣。主要看验证 AP、几何误差，以及质量分数对几何质量的排序效果；训练 target MSE/MAE 只检查拟合连续目标的情况。

## 启动与文件

```bash
cd /home/zhangyan/code/hgsfusion-research
TRAIN_GPUS=0,1,2,3 bash tools/research/run_diffusion_shared_reader_full.sh
```

仍是四卡、每卡 batch=1、25 epochs，沿用原学习率策略；当前扩散模块从零初始化，图像分支保留通用预训练。训练结束后只验证 epoch 15–25（包含第15轮，共11轮）；训练脚本使用 `--num_epochs_to_eval 10`，现有代码计算起点 `25-10=15`，并用 `epoch >= 15` 选择 checkpoint。epoch 1–14 仍正常训练和保存，不做完整验证集评测。

当前默认输出标签为 `diffusion_shared_reader_scratch_image_depth_ref_full_<时间戳>`，另外开启了参考深度头的独立LiDAR监督，详见最新版本说明。不会自动续训上轮结果。此修改未启动全量训练。

修改位置：

- `pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py`：配置解析、连续目标、三路 BCE、表面边界规则和统计。
- `tools/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend.yaml`：显式开启 Gaussian 连续目标，宽度 0.5 m。
- `tools/research/run_diffusion_shared_reader_full.sh`：新的默认输出标签。
- `tools/research/run_s1_quality_full.sh`：训练后验证从第15轮开始，并在运行清单记录验证起止轮次。
- `tools/research/smoke_diffusion_image_attention.py`：检查连续统计并输出质量头指标。
- `tests/test_continuous_reader_quality.py`：连续边界、三路梯度与归一化、无标签/空样本、梯度隔离、无 LiDAR 推理、权重兼容、主配置检查。

仅连续质量修改阶段的验证记录位于 `output/test/1024/continuous_reader_quality/`；后续加入从零初始化及图像深度分支的检查位于 `output/test/1024/scratch_image_depth/`。

- 99 项单元测试通过，其中新增 6 项连续质量检查；历史 hard 模式测试仍通过。
- 空闲 GPU 4 上的两帧真实数据 AMP 前向、反向及隔离优化器更新通过，质量头和各检查模块梯度有限且非零。
- 无 LiDAR 验证帧推理通过，训练脚本 dry-run 和原 DSM/SE 后端配置检查通过。
- 小样本检查验证代码与梯度接通，不代表验证集 AP 已提高。
