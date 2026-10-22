# S1 + 局部三维 LiDAR 表面监督：全量训练

新配置：`tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_quality.yaml`。
本版本从现有S1、β=0.5、独立Reader质量头出发，增加训练阶段的局部三维表面深度弱监督。
全量训练由用户启动。10月19日首次正式运行在约第37步遇到空支持矩阵的CUDA eigh错误，已补充数值修复；详见 `fix_lidar_surface_eigh_2026-10-19.md`。

## 四卡直接运行

```bash
cd /home/zhangyan/code/hgsfusion-research
TRAIN_GPUS=0,1,2,3 bash tools/research/run_s1_surface_quality_full.sh
```

默认使用 `/home/zhangyan/.conda/envs/hgsfusion/bin/python`，四卡、每卡batch1、总batch4、SyncBN、AMP初始scale128、固定随机种子、完整5139训练帧、25 epochs。训练后评估25个checkpoint的1296帧val。

每次创建新的时间戳目录：

```text
output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_surface_quality/
    s1_surface_quality_full_YYYYMMDD-HHMMSS/
```

可指定名称：

```bash
TRAIN_GPUS=0,1,2,3 TRAIN_TAG=s1_surface_quality_full_1019 \
  bash tools/research/run_s1_surface_quality_full.sh
```

仅显示命令、不创建目录、不训练：

```bash
TRAIN_DRY_RUN=1 bash tools/research/run_s1_surface_quality_full.sh
```

沿用上一轮的原始图像/diffusion初始化，检测器与优化器重新初始化，不加载上轮epoch15继续训练。与上一轮质量头模型的参数结构相同。脚本保存源码快照、配置/初始化权重哈希、完整数据数量；已有同名目录会拒绝启动，防止误续训。权重直接写新实验目录的 `ckpt/`。

## 新增监督如何产生

1. 数据集只在训练阶段额外加载目标：每个有LiDAR投影的像素保留最近相机Z的**真实LiDAR相机XYZ**，存为 `[pixel_id, X_cam, Y_cam, Z_cam]`，collate时另加batch列。它们不混入检测器雷达点。
2. 新目标在数据增强完成后加入，保持原始相机视图；生成器沿用增强前的uv、相机Z和射线边界完成匹配。
3. 原2px直接监督和6px S1先处理。表面教师只处理两者都未匹配、且生成点在有效范围内的候选，不覆盖旧标签，不改变旧项分母。
4. 在12px×24px半径的椭圆内找实际测量支持，以最近可达支持为种子，按深度差≤1.5m、3D距离≤2.5m形成局部簇，最多取32点。
5. 用测量XYZ的加权3D协方差拟合法向量，剔除点平面残差>0.15m的离群支持后再拟合一次。
6. 通过下列检查后，求固定相机射线与平面的交点，得到伪深度Z*。它仍属于弱标签。

像素邻域仅用于检索支持；拟合、残差、连通距离均在真实三维相机坐标系下计算。不是把相邻像素的深度平均后称为三维表面。

## 默认几何检查

拟合前先拒绝不足/无效支持；有效3×3协方差使用CPU FP64分解，单个求解失败只取消该候选的表面标签，避免中断DDP。

- 至少6个支持，去离群后的支持比例≥80%。
- 中间特征值≥1e-4 m²，最小/中间特征值比≤0.05，拒绝共线和明显非平面支持。
- 平面加权RMSE≤0.08m。
- 查询必须位于支持投影的凸包内，不允许无限平面外推。
- 射线与法向的绝对余弦≥0.05，抑制掠射的不稳定交点。
- `RMSE / abs(n·ray)`≤0.35m，作为深度不稳定性的启发式指标，并非已校准的概率标准差。
- 交点到最近内点的3D距离≤1m。
- **全邻域最近实测点**到该平面的残差≤0.15m，即使那个点在原射线深度区间外，也不能被先筛掉后忽略。用于防止可达前景平面覆盖明显的另一深度层。
- 交点深度仍满足原3m位移、±2m雷达径向范围和正相机深度约束。

这些条件只控制训练标签是否可信；没有把前景分割改成硬约束，检测输入仍保留所有物理有效生成点。

## 损失与质量头

新增表面项只监督最终生成深度，不新增扩散噪声目标：

```text
L_surface_raw = sum(w_surface * SmoothL1_beta0.5(Z_generated - Z_surface)) / N_accepted
L_surface     = 0.025 * min(successful_steps / 500, 1) * L_surface_raw
L_total       = 原S1质量头版本总损失 + L_surface + L_quality_surface
```

因此旧2px/S1的x0和noise MSE不变，候选射线和扩散预算不变；表面深度是弱参考，不冒充精确实测x0。表面教师不使用生成深度来拟合/选择支持，也不消耗随机数。

`w_surface`由有效支持数、拟合残差、深度不稳定性、支持距离构成。先预留直接监督与S1的实际像素权重，再约束表面项，使每个原始实测支持像素的总名义监督质量≤1。日志中区分accepted、positive-weight和effective mass；不能只看标签位置数。

Reader额外使用低权重表面质量BCE，原直接/S1 BCE项保持原分母。令表面误差e、拟合不稳定性s：只有 `e+2s<0.5m` 或 `e-2s>=0.5m` 才给质量头正/负标签，跨越阈值的模糊情况忽略。2s仅是工程模糊区间，不解释为统计95%区间。

质量BCE的表面相对系数为 `0.25 * min(successful_steps/500,1)`，外层仍为0.1。输入/标签detach，质量头由自己的loss训练；检测端使用detach后的质量分数。质量loss不通过标签移动生成点。

推理既不加载表面测量，也不运行拟合，不增加模型参数、backbone或采样次数；旧S1配置缺省关闭新增项。

## 已执行检查和局限

- 原版63项CPU回归通过；数值修复后扩展为67项通过。原测试覆盖斜面/平移投影、最近深度保留、共线/边界/双层/不可达拒绝、支持质量上限、纯表面loss到生成器的梯度、质量模糊标签、可变测量数collate、多帧隔离、旧损失不变及无LiDAR推理。
- 真实数据四卡正式入口完成短训练和验证；最终冲突检查版本还执行了断点恢复短检查。结果见 `output/test/1019/surface_supervision_checks/implementation_checks.json`。
- 固定上一轮epoch15，在32帧val上运行离线审计；原depth_map与保留测量XYZ后的depth_map逐像素完全一致。
- 该32帧S1覆盖39.889%，加入表面后41.671%，增加约1.78个百分点；每帧平均17.53个accepted、16.13个有正权重点、有效质量14.10。这个版本是小幅、谨慎补充，不是把绝大多数未知点变成真值。
- 随机留出20%实测像素后，S1/直接仍未匹配的查询中接受172个：MAE0.0897m，P950.2073m，>1m比例0.58%。
- 留出25%图像行带时接受252个：MAE0.5057m，P950.4327m，>1m比例3.17%，仍有少量大离群值。行带不是物理LiDAR扫描环；这些查询是测量像素附近的遮挡诊断，不等于真实生成空洞的标签错误率。
- 只取“参考真值也在可达区间内”的子集时误差更小，但不能隐藏完整接受集合的上述错误。当前关联仍受遮挡、雷达锚点及固定射线限制，不能承诺AP收益。

不应通过统一放宽平面/物理检查来追求高覆盖率。新一轮应同时看新增正权重点数、实际表面loss、前景检测AP和错误尾部。

## 日志与产物

训练日志新增：

```text
LiDAR surface: eligible ..., accepted ..., positive-weight ...;
mass ..., coefficient ..., loss ...; plane RMSE ..., depth uncertainty ...;
quality labels ...
```

表面系数第一步为0，第501次成功更新开始达到0.025；AMP跳步不推进计数，checkpoint恢复该计数。原 `diffusion_supervised_union` 更新为直接+S1+表面位置并集，需结合新增表面日志读，不应再仅解释为直接+S1。

- 生产教师：`diffusion_online/surface_teacher.py`
- 离线审计：`tools/research/audit_surface_supervision.py`
- 最终32帧结果：`output/test/1019/surface_supervision_checks/audit_val32_final/results.json`
- 原始支持与逐查询结果：同目录 `surface_queries.npz`
- 早期未加最近点冲突检查的审计保留在 `audit_val32/`，不要当作最终版本。

离线检查复现：

```bash
/home/zhangyan/.conda/envs/hgsfusion/bin/python tools/research/audit_surface_supervision.py \
  --ckpt output/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_s1_quality/s1_beta05_quality_full_20261019-013204/ckpt/checkpoint_epoch_15.pth \
  --frames 32 --output output/test/1019/surface_supervision_checks/audit_val32_repeat
```

若要恢复本次正式实验，使用同一surface配置、同一tag和该新目录内的checkpoint，通过 `tools/train.py --ckpt ...` 恢复；不要把旧实验的iteration/LR日程当作本轮从头训练。
