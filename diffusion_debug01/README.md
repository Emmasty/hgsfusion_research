# 固定候选诊断与一维深度残差扩散

本目录只读入已有的 [雷达锚点 v3 试验](../diffusion_test/RADAR_PRIOR_PILOT.md)权重及导出，另训练一个**一维相机深度残差**去噪器。RHGM 不作为输入。LiDAR 只用于训练的深度损失及评估配对，扩散干净样本来自冻结基础预测器的停止梯度输出。

## 试验设置

- 训练：`test_data_dif` 的 8 个局部 train 帧，每帧固定种子抽 256 个雷达锚点；一维与旧三维模型均训练 4 轮，使用相同的冻结基础预测器、候选先验、图像/雷达条件、深度损失权重 0.1、图像条件丢弃率 0.15。
- 评估：4 个局部留出帧 `02466 03860 07496 08901`，均来自 VoD 官方 train，**不是官方 val/test**。推理使用检测范围内全部雷达锚点，每点 8 个球坐标候选。
- 所有方法固定同一候选索引、来源雷达索引、候选像素以及最近 LiDAR 回波索引，按候选像素与 LiDAR 投影距离 ≤2 px 配对。总计 41,768 个候选，5,653 条配对记录。同一 LiDAR 回波允许被多个候选复用；配对不设置深度差阈值。
- `base`、`base+noise`、一维及旧三维扩散输出统一使用**三维残差模长 3 m**的几何约束；未截断的基础预测器另记为 `base_teacher`，用于核对原权重。随机对照在基础预测深度上添加标准差 1 m 的零均值高斯扰动，独立抽 4 次取中位数。扩散也抽 4 次取中位数，8 步 DDIM。
- 一维方法将预测深度沿候选相机射线恢复为 XYZ，因而保持候选像素。旧三维方法使用原先保存的 XYZ 结果，作为附加诊断。**旧三维输出会改变像素位置；固定候选 MAE 只隔离深度误差，不能代表其最终点位置准确。**

## 复现命令

在仓库根目录运行；下列命令会在本目录产生新文件。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
for FRAME in 02466 03860 07496 08901; do
  OMP_NUM_THREADS=4 "$PY" diffusion_debug01/audit_stage1.py \
    --frame "$FRAME" \
    --checkpoint test_data_dif/checkpoints/radar_prior_proxy_v3.pt \
    --export "test_data_dif/plots/radar_prior_proxy_v3_$FRAME.npz" \
    --mask-file "test_data_dif/masks/$FRAME.npz" \
    --radar-root test_data_dif/radar_5frames --lidar-root test_data_dif/lidar \
    --output-prefix "diffusion_debug01/stage1/$FRAME"
done
```

```bash
OMP_NUM_THREADS=4 "$PY" diffusion_debug01/train_1d.py \
  --base-checkpoint test_data_dif/checkpoints/radar_prior_proxy_v3.pt \
  --radar-root test_data_dif/radar_5frames --lidar-root test_data_dif/lidar \
  --mask-dir test_data_dif/masks --max-train-anchors 256 \
  --epochs 4 --batch-size 128 --device cpu \
  --output diffusion_debug01/checkpoints/depth_1d_proxy_4ep.pt
```

```bash
for FRAME in 02466 03860 07496 08901; do
  OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/mpl-diffusion-debug01 "$PY" \
    diffusion_debug01/evaluate_1d.py --frame "$FRAME" \
    --checkpoint diffusion_debug01/checkpoints/depth_1d_proxy_4ep.pt \
    --baseline-export "test_data_dif/plots/radar_prior_proxy_v3_$FRAME.npz" \
    --mask-file "test_data_dif/masks/$FRAME.npz" \
    --radar-root test_data_dif/radar_5frames --lidar-root test_data_dif/lidar \
    --steps 8 --draws 4 --random-sigma-m 1 --max-3d-residual-m 3 \
    --device cpu --plot --output-prefix "diffusion_debug01/stage2/$FRAME"
done
MPLCONFIGDIR=/tmp/mpl-diffusion-debug01 "$PY" diffusion_debug01/summarize.py \
  --stage1-dir diffusion_debug01/stage1 --stage2-dir diffusion_debug01/stage2 \
  --frames 02466 03860 07496 08901 --output-prefix diffusion_debug01/summary
```

`stage1/<帧>.csv/.json` 包含残差、相关性、LiDAR 配对、深度分组、投影及重复点诊断。`stage2/<帧>.csv/.json/.npz/.png` 包含四方法的逐候选误差、点云和诊断图；`.npz` 不含 LiDAR。`summary.csv/.json/.png` 合并全部留出帧，并逐条验证两个阶段使用相同候选和 LiDAR 目标。

## 第一阶段发现

- 坐标校验通过：先验 XYZ 经相机投影、逆投影的最大往返误差在本次浮点输出中为 0；相机射线深度导数误差约 `1e-7`。这里的“深度”是**相机坐标 Z**；它与雷达原点的欧氏距离并不相同，四帧配对候选的中位差约 0.69–1.14 m。
- 旧三维扩散的投影漂移中位数 **54.06 px**，90 分位 **228.20 px**；基础预测器的漂移约 `1e-5` px。三维扩散残差偏离候选相机射线的平均模长约 **0.92 m**，29.4% 候选的三维残差达到原有 3 m 截断上限。未见坐标变换错误；缺少横向监督及残差截断都是更直接的排查方向。
- 5,653 条候选配对只有 **4,666 个不同 LiDAR 回波**，即 987 条记录复用了某个回波。另有 **278 条**配到检测范围外的 LiDAR 点；这组的基础/一维扩散 MAE 约 29.34/29.10 m，而检测范围内的 5,375 条是 7.41/7.50 m。像素近邻不能保证同一物体表面。
- 以 0.1 m 体素统计，旧三维扩散的虚拟点内部有 **220 条重复体素记录**；与原始雷达合并后，新增虚拟点造成 **291 条增量重复体素记录**。另有 257 个虚拟点离某个原始雷达点不超过 0.1 m。这些是几何冗余统计，不等于真实重复回波。

## 第二阶段对照

下表是在**同一 5,653 条候选和 LiDAR 配对**上计算的相机深度 MAE。基础预测器使用统一的 3 m 几何约束；未约束的原基础预测器为 8.38 m，仅作历史口径核对。

| 方法 | MAE (m) |
|---|---:|
| 雷达球坐标先验 | 9.07 |
| 确定性深度修正 | **8.49** |
| 确定性修正＋高斯扰动 | 8.52 |
| 一维深度残差 Diffusion | 8.56 |
| 旧三维残差 Diffusion（附加诊断） | 8.57 |

一维扩散的投影漂移最大值小于 **0.0001 px**，解决了本次诊断中的横向漂移；它的残差与冻结基础预测残差的相关系数为 **0.978**，深度 MAE 仍未超过确定性修正。不能据此声称扩散带来了增益。分组显示，原始先验已经与 LiDAR 相差 <2 m 的 2,031 条配对上，先验 MAE 是 0.69 m，而确定性修正和一维扩散升至约 1.23/1.24 m；这提示后续应先研究仅凭雷达与图像条件判断何时缩小修正，不能在推理时用 LiDAR 差值做门控。

本轮没有重新训练旧三维模型，也未计算检测 AP。新一维模型与旧三维模型对齐了训练轮数、候选、基础条件、扩散步数和采样次数；三维输出会改变投影位置，且损失维度与残差表示不同，因此两者 MAE 的微小差别不足以归因为维度单一因素。当前更确定的结论是：一维参数化消除了横向投影漂移，扩散训练尚未证明优于基础预测器。
