# 扩散过程中的 radar-query / camera-KV cross-attention

已接入生产网络，但没有启动全量训练。本版本不新增LiDAR教师、候选组self-attention或三维位移。

## 数据流与改动范围

新配置：`tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_cross_attention.yaml`。

```text
ImageVFE.ffn：ResNet101与现有四尺度通道投影，只计算一次
    ↓
OnlineRadarDiffusion：雷达条件＋xt＋时间构成Q，局部图像特征构成K/V
    ↓
ImageVFE.f2v → 原有RadarVFE/Reader → ImageBEVProjector → 原有后端融合与检测
```

- Query：沿用预训练条件MLP和深度参考头，但输入23维特征中的mask_score、image_quality置零，16维patch视觉槽置零。因此Query保留雷达属性、邻域统计及标定/候选几何，没有图像外观或掩码分数。再加入当前带噪残差与16维正余弦时间嵌入。
- 旧patch CNN在本变体中冻结并不执行；保留参数名便于识别旧初始化。图像块仍用于原有亮度质量计算。
- K/V：已有四尺度64通道特征，各取候选UV附近3×3窗口，共36个token。加入窗口位置和尺度编码，64维、4个attention heads。
- ResNet101骨干沿用冻结配置；共享的四尺度通道投影同时接收几何与检测梯度。这是新条件路径带来的训练耦合，后续需关注几何收益是否转化为AP。
- 每帧只采样和投影一次K/V，各DDIM步骤复用；Query随xt与时间更新。直接LiDAR和S1随机时间噪声训练同样使用对应候选的K/V。
- 输出保留预训练标量去噪MLP，并添加小幅图像残差分支，gain初始0.1、可学习。新增39426个参数，去噪器总计48003个参数。
- K/V使用实际翻转后的image_uv；采样按padded图像尺寸归一化，并根据当前帧有效宽高排除padding和越界token。
- IMAGE_DROPOUT同步禁用图像context；全无有效token时精确回退到本变体的雷达条件MLP输出。原有亮度质量对图像残差作软缩放，未增加前景硬筛选。
- LiDAR仍仅提供训练损失。直接残差x0、S1与可靠表面标签、β=0.5、Reader几何质量监督全部沿用当前版本。
- 生成点仍沿固定候选射线移动，训练4步、验证8步；Reader、Pillar骨干和后端融合不改变。

旧配置未启用IMAGE_CROSS_ATTENTION时，继续执行原有生成器和FusionVFE顺序，旧生成器state_dict结构不变。

## 初始化与对照注意

新训练入口使用原始图像/代理扩散初始化与新建检测器、优化器；不自动恢复旧实验。原去噪器net的预训练权重精确复制，新attention参数重新初始化。Query移除了旧的图像块条件，所以新版本初始化输出不保证与旧模型一致。

旧checkpoint可以用于后续显式部分加载，但不应使用旧模型和优化器状态强行resume新结构。新模型自身已通过严格state_dict保存/加载往返测试。

相对当前表面质量配置，YAML参数只新增IMAGE_CROSS_ATTENTION。结构变体同时改变了视觉条件的获取方式和去噪网络容量；后续若要归因于attention，需要补做相同深视觉特征的池化拼接对照。

## 验证结果

- 全套80项unittest通过，包括8项新增测试；详细日志在 `output/test/1021/diffusion_image_cross_attention/unit_tests.log`。
- 分别仅使用直接LiDAR噪声loss、仅使用采样深度loss，确认Q/K/V、图像特征投影和条件MLP获得有限非零梯度。
- S1弱噪声监督也已确认使用视觉context并更新K投影。
- 验证翻转UV与padding采样、全窗口无效与图像dropout精确回退、Query排除图像字段、缺失LiDAR时零辅助loss、验证标签不影响输出，以及生产FusionVFE只计算一次图像FFN的实际顺序。
- GPU0真实数据验证：两个训练帧08745、00679，执行完整检测器AMP前向/反向；Q/K/V、图像投影、雷达条件与共享图像通道投影梯度均有限非零，没有权重更新。
- 一帧验证数据执行完整FP32推理，输入不含diffusion_depth_map或diffusion_surface_points；同时检查非空的NMS前分类与框回归张量、生成点及最终输出均有限。未训练检测器此次最终输出0个框，不能用于精度判断。
- GPU验证使用scale=128，旨在验证图和精度路径，不代表全量训练初始loss scale无需适应。训练入口沿用已有GradScaler配置。
- 未运行AP评测；上述检查不构成涨点证据。

初次GPU原始结果：`output/test/1021/diffusion_image_cross_attention/results.json`。入口为 `tools/research/smoke_diffusion_image_attention.py`，默认只做前后向验证、不保存checkpoint，显式传入 `--step_optimizer` 可执行两次隔离更新。

## 正式优化器参数覆盖修复

初次GPU检查使用临时SGD，未覆盖正式adam_onecycle构建路径。用户启动四卡时，已有完整性检查发现 `denoiser.level_embedding`、`denoiser.image_gain` 未进入优化器，因此在训练迭代前退出。

根因是正式优化器只flatten叶子模块，而这两个参数直接注册在带子模块的父模块上。修复在保留原叶子参数组后，将尚未覆盖的可训练父模块参数加入已有非BN组，不重命名模型参数、不删除完整性检查。原本没有遗漏参数的模型保持参数组顺序不变。

已新增3项正式优化器回归，验证两种Adam包装优化器均完整且不重复地覆盖新参数、真实attention损失能更新embedding和gain、共享参数不重复收集、冻结参数排除、BN组保留，以及旧叶子结构的参数顺序与optimizer state恢复。全套共83项测试。

GPU补查使用配置中的adam_onecycle、OneCycle调度器与AMP，并显式执行两次隔离更新；结果与日志另存 `output/test/1021/diffusion_image_cross_attention_optimizer_fix/`。不写checkpoint，不启动全量训练。新全量入口会额外保存优化器与调度器源码快照。

## 四卡全量命令

在仓库根目录运行：

```bash
TRAIN_GPUS=0,1,2,3 bash tools/research/run_s1_surface_cross_attention_full.sh
```

默认4卡、总batch=4（每卡1）、25轮、AMP、SyncBN、每轮保存与验证，使用新的时间戳目录。Python默认使用 `/home/zhangyan/.conda/envs/hgsfusion/bin/python`，不依赖当前shell是否激活环境。

只打印命令、不创建训练输出：

```bash
TRAIN_DRY_RUN=1 bash tools/research/run_s1_surface_cross_attention_full.sh
```

输出目录：

```text
output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_cross_attention/
  s1_surface_cross_attention_full_<时间戳>/
```

入口会保存配置、初始化权重哈希与包含新attention实现的源码快照。TensorBoard新增 `diffusion_image_attention_gain`、`diffusion_image_token_valid_fraction` 和 `diffusion_image_context_available`；原去噪器梯度统计包含所有新增attention参数。
