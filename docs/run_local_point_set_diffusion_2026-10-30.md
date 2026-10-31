# 局部点集 XYZ 扩散：实现与入口

本次仅接入前端局部点集生成及其训练标签。现有 shared Reader、LayerNorm、weighted_max、残差门控、图像 F2V、DSM、SE 和检测头沿用射线版。没有实现第二阶段的生成点 Pillar 软分配。

## 核心路径

1. `diffusion_online/point_set_diffusion.py`
   - `group_candidates`：按真实雷达来源分组；图像边界造成候选不足时使用 padding mask，候选顺序无语义。
   - `LocalImagePointSetDenoiser`：输入当前 XYZ 带噪状态、雷达条件、候选相对来源的位置和时间；同源 self-attention 后进行局部图像 cross-attention，输出三维噪声。
   - 图像 K/V 在候选初始投影附近准备一次，在各扩散步复用。没有逐步移动 K/V 窗口，也没有 LiDAR K/V。
   - `sample_point_set`：可微 DDIM，训练 4 步、验证 8 步。每步对重建的 clean 三维位移作欧氏范数限幅，避免独立逐轴限幅扩大总体位移。
   - `constrain_generated_points`：最终 XYZ 可沿任意方向移动；保留最大位移、来源距离容差、检测范围和 FOV 约束，必要时回退到较短位移。它不读取 LiDAR 或前景阈值。
2. `diffusion_online/point_set_teacher.py`
   - `local_lidar_point_sets`：从原始测量 XYZ 构造局部教师，不通过像素最近邻/深度插值生成目标。
   - 在预测前用同源候选的中心选取 1.5 m 内的最近 LiDAR 种子，再取种子周围 0.6 m 的局部点集，最多 32 点、至少 4 点，0.1 m 体素去重。
   - FPS 选择与有效候选数相同的不同目标点，再对固定候选做最小总代价一对一匹配；四个候选只需评估 24 个排列。匹配不随扩散时间或预测坐标变化。
   - 对复用的 LiDAR 支持保留测量级监督质量上限。缺少支持的来源不产生几何标签，也不视为负例。
3. `pcdet/models/backbones_3d/vfe/online_radar_diffusion.py`
   - `X0_TARGET=lidar_local_xyz_set` 启用 `_point_set_frame`，其余模式保留原路径。
   - 继续使用原候选产生、来源选择、雷达条件编码和图像特征接口；不加载旧的一维扩散 checkpoint。
   - 移动后重算 UV、前景类别/分数、图像质量、Doppler 投影及位移元数据。`depth_shift` 仅作为最终相机 Z 差值上下文，不再限定点的移动方向。
   - Reader 的质量误差改为生成点到其固定局部 LiDAR 教师集合的欧氏最近距离。沿用连续 Gaussian affinity + BCE 接口和缺失监督忽略规则。
4. `pcdet/datasets/kitti/vod_dataset.py` 和 `pcdet/datasets/dataset.py`
   - 新训练字段 `diffusion_lidar_points`：LiDAR 自身标定得到的原始相机 XYZ，保留同一像素内的多个测量，不做 z-buffer 像素合并。
   - 通过公共相机坐标系变换到原始 radar 坐标；几何数据增强仍仅在对应阶段处理。
   - 仅训练模式读取和拼接该字段，验证不读取 LiDAR 文件。

## 学习目标

对同源第 j 个候选，固定匹配后的测量目标为 y_j：

```text
x0_j = (y_j - prior_j) / 2.0 m
xt_j = sqrt(alpha_t) * x0_j + sqrt(1 - alpha_t) * epsilon_j
```

同源候选共享一个 t，但每个候选的三维 Gaussian 噪声独立。2.0 是显式归一化尺度，不是坐标额外乘二，也不是可学习参数。x0 不截断到 [-1,1]；目标匹配保证物理位移可达，采样重建受 3 m 范数上限约束。

```text
L_frontend = 0.1 * L_noise + 0.1 * L_set
L_set = 0.5 * (L_generated_to_lidar + L_lidar_to_generated)
```

- `L_noise`：XYZ 噪声 MSE，先在同源有效候选间平均，再按教师支持权重在来源间平均。
- 两个集合项使用以米为单位的欧氏最近距离，再计算 beta=0.5 的 SmoothL1；分别限制离开测量表面和点集覆盖不足。
- Reader 另有沿用的连续几何质量 BCE，外层权重 0.1；目标为 `exp(-0.5 * (xyz_support_error / 0.5 m)^2)`，不是已校准的正确概率。
- 旧相机 Z 深度损失、参考深度直接监督、S1 和射线交面教师在新配置中关闭，避免与 XYZ 点集目标混用。
- 本版未新增平面法向损失、额外排斥损失或 Pillar 软分配。双向距离可减少坍缩诱因，但不保证点集一定均匀分布。

日志重点看 `diffusion_point_set_supervised_sources`、`diffusion_lidar_matched`、`diffusion_xyz_support_mae_m`、`diffusion_set_precision_loss_raw`、`diffusion_set_coverage_loss_raw`、`diffusion_set_loss_weighted` 和 `diffusion_xyz_backtracked`。支持误差是训练教师上的最近集合距离，不是真实点对点 MAE，也不能代替检测 AP。

## 运行

四卡全量入口：

```bash
TRAIN_GPUS=0,1,2,3 bash tools/research/run_local_point_set_full.sh
```

默认每卡 batch=1、总 batch=4、25 epochs、AMP + SyncBN，epoch 15 开始验证；扩散及条件编码器随机初始化，保留已有图像预训练。最多 256 来源 × 4 候选，独立新输出目录，不自动恢复旧实验。

2026-10-30 后续启动的训练已切换为：完成第 15、16、…、25 轮后分别立刻验证一次，再进入下一轮；训练结束不重复验证。正在运行的实验不变。实现与参数见 `docs/run_epoch_validation_2026-10-30.md`。

新入口默认设置 `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`，可通过已有环境变量覆盖。完整网络检查在默认分配器下曾于旧 F2V 的 cuDNN 卷积重计算阶段失败；加入该设置后通过。它是显存分配策略，不改变 F2V 计算。

只查看命令与输出目录：

```bash
TRAIN_DRY_RUN=1 bash tools/research/run_local_point_set_full.sh
```

少量真实数据的完整网络检查（两次训练前后向和优化器更新、一次验证推理，非 AP 实验）：

```bash
CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 \
  /home/zhangyan/.conda/envs/hgsfusion/bin/python \
  tools/research/smoke_diffusion_image_attention.py \
  --cfg_file tools/cfgs/hgsfusion/hgsfusion_vod_local_point_set_diffusion.yaml \
  --output output/test/1030/local_point_set_smoke --step_optimizer
```

CPU 检查：

```bash
/home/zhangyan/.conda/envs/hgsfusion/bin/python -m unittest discover -s tests -v
```

## 实验边界

局部几何连通约束无法保证相邻或接触物体处的关联一定正确；本版不引入 GT 物体 ID 来解决它。一个来源附近的远距离/遮挡表面也可能没有足够 LiDAR 支持。需要实际统计覆盖率，不能将几何匹配通过率等同于标签正确率。

## 本次验证

- 全部 CPU 测试及严格后端配置对照通过，新增测试覆盖分组置换、来源隔离、三维目标匹配、梯度、空教师、跨射线位移后的语义更新及优化器参数覆盖。
- 真实数据两次 AMP 前后向及优化器更新通过；同源 attention、图像 Q/K/V、条件编码器、Reader 质量头均有有限梯度，检测梯度能到达生成 XYZ。
- 两次检查的峰值分配约 6.08 / 6.11 GiB；同机还有其他 GPU 进程，不能用该检查报告训练吞吐。
- 验证数据不携带任何 LiDAR 教师，稠密检测 logits/boxes 和生成点均有限。
- 原始结果：`output/test/1030/local_point_set_smoke/results.json`。这是接口和数值检查，不是收敛或 AP 结论。

Reader 沿用当前实验实现，并不等于原始 HGSFusion Reader。本版的主要对照是原射线版 + 同一 Reader；与原 RHGM 的严谨比较仍需对齐三类点角色、预算、属性、初始化和 Reader 设置。原先的单点 XYZ 小试以及 32 步结果保留，不把小试权重用作全量训练初始化。本版也未证明优于局部点集回归，需要后续同条件实验。
