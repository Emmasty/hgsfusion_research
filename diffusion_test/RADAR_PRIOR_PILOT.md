# 雷达锚点代理残差扩散：小样本试验

这条试验路径独立于已有的实例掩码扩散。输入是 VoD 原始 7 列雷达和相机图像；Mask2Former 掩码可选。RHGM 不参与候选、训练或推理。LiDAR 只用于训练深度损失所需的像素配对和留出帧评估，不作为网络输入，也不直接构造扩散的干净点云样本。

## 实际实现

1. [radar_prior_data.py](radar_prior_data.py) 对检测范围内每个原始雷达回波生成 8 个球坐标高斯扰动候选。距离、方位角和俯仰角标准差分别暂设为 0.4 m、1°、0.5°；这些是**试验超参数，不是已标定的 DOA 协方差**。图像视野外的雷达仍可产生候选。
2. 条件包含锚点 7 列雷达属性、8 邻域 XYZ 均值和标准差、候选几何、相机投影位置、9×9 RGB 图像块，以及“实例分数 × 二值掩码”的软支持值。后者**不是校准过的像素前景概率**。无掩码或视野外时为零，不决定是否生成候选。过曝/欠曝块通过简单的饱和像素比例降低图像特征权重。
3. [radar_prior_model.py](radar_prior_model.py) 的确定性基础预测器先用 LiDAR **深度**损失训练，输出沿相机射线的局部深度修正。基础预测的三维残差经停止梯度成为扩散代理样本 `x0`。小型 MLP 学习对这个代理残差加噪后的噪声，同时仅通过米制深度损失使用 LiDAR。去噪条件显式包含基础预测的深度修正。训练时 15% 的批次丢弃图像特征和掩码支持。
4. 推理从高斯噪声经 DDIM 生成三维残差并加到雷达先验候选；默认 8 步、4 次抽样，按坐标中位数聚合。
5. 导出阶段限制生成残差为 3 m，按采样离散度、离锚点距离及软图像支持计算**启发式**分数，再以 0.5 m 体素每格最多 4 点控制密度。原始 7 列雷达始终单独保存。生成点只保存 XYZ、来源索引和置信度，**没有伪造真实 Doppler/RCS 或类别**，目前还没有接入检测器。

当前的三维残差代理由深度预测器给出；LiDAR 深度只能监督相机射线方向，横向几何缺少真实监督。扩散学习的是代理分布，不能称为真实致密雷达点云的生成模型。这里还没有训练检测损失或可学习的点可信度头。

## 复现

在仓库根目录执行。训练集是 `test_data_dif` 的 8 个本地 train 帧；每帧随机抽 256 个有效雷达锚点降低 CPU 试验成本。推理时 `--max-anchors 0` 使用检测范围内全部雷达回波。去掉训练命令中的 `--max-train-anchors 256` 可使用全部训练锚点。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
OMP_NUM_THREADS=4 "$PY" diffusion_test/train_radar_prior_diffusion.py \
  --radar-root test_data_dif/radar_5frames --lidar-root test_data_dif/lidar \
  --mask-dir test_data_dif/masks --max-train-anchors 256 \
  --base-epochs 4 --diffusion-epochs 4 --batch-size 128 --device cpu \
  --output test_data_dif/checkpoints/radar_prior_proxy_v3.pt
```

```bash
for FRAME in 02466 03860 07496 08901; do
  OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/mpl-radar-prior "$PY" \
    diffusion_test/evaluate_radar_prior_diffusion.py \
    --frame "$FRAME" --checkpoint test_data_dif/checkpoints/radar_prior_proxy_v3.pt \
    --radar-root test_data_dif/radar_5frames --lidar-root test_data_dif/lidar \
    --mask-file "test_data_dif/masks/$FRAME.npz" --max-anchors 0 \
    --steps 8 --draws 4 --device cpu --preview \
    --output-prefix "test_data_dif/plots/radar_prior_proxy_v3_$FRAME"
done
```

```bash
"$PY" diffusion_test/summarize_radar_prior.py \
  --report test_data_dif/plots/radar_prior_proxy_v3_02466.json \
  --report test_data_dif/plots/radar_prior_proxy_v3_03860.json \
  --report test_data_dif/plots/radar_prior_proxy_v3_07496.json \
  --report test_data_dif/plots/radar_prior_proxy_v3_08901.json \
  --output test_data_dif/plots/radar_prior_proxy_v3_summary.json
```

每帧 `.npz` 保存原始雷达、先验/基础/扩散 XYZ、雷达来源索引及导出标志；`.csv` 保存固定候选与 LiDAR 的逐点深度；`.json` 保存误差和覆盖率；`.png` 是四格投影预览。LiDAR 仅写入评估 CSV/JSON，不写入生成点 `.npz`。

## 首轮结果

4 个留出帧全部属于 VoD 官方 train；它们只在本目录的小样本划分中未参与训练。下面的 MAE 以**同一候选像素**配对 2 px 内最近 LiDAR 回波，固定 5,653 个候选求均值。一个 LiDAR 回波可能重复对应多个候选；配对没有深度一致性门槛。数值单位为米。

| 留出帧 | 配对候选 | 球坐标先验 MAE | 基础预测器 MAE | 扩散 MAE |
|---|---:|---:|---:|---:|
| 02466 | 1,250 | 11.37 | 11.31 | 11.50 |
| 03860 | 1,025 | 9.80 | 8.90 | 9.10 |
| 07496 | 1,256 | 7.68 | 6.78 | 6.87 |
| 08901 | 2,122 | 8.18 | 7.35 | 7.60 |
| **合并** | **5,653** | **9.07** | **8.38** | **8.57** |

4 帧总共生成 41,768 个候选，其中 34,570 个没有掩码支持。固定在掩码外的 4,395 个已配对候选，先验/基础/扩散 MAE 为 9.13/8.37/8.58 m。Diffusion 在本轮**没有稳定超过确定性基础预测器**。

覆盖率评估只取距离检测范围内原始雷达投影 20 px 内的 42,446 个 LiDAR 回波，统计 2 px 内是否有生成点；`2D+2m` 还要求最近投影生成点与 LiDAR 深度差不超过 2 m。这里的“匹配”是投影邻近，不保证同物体。

| 点集（均保留原始雷达） | 2D 匹配回波 | 2D+2m 匹配回波 |
|---|---:|---:|
| 原始雷达 | 1,270 | 498 |
| 原始雷达＋球坐标先验 | 8,928 | 3,326 |
| 原始雷达＋基础预测器 | 8,976 | 3,196 |
| 原始雷达＋全部扩散预测 | 7,770 | 1,732 |
| 原始雷达＋筛选后扩散点 | 7,648 | 1,672 |

01487 的自行车区域（诊断矩形 x=450:750、y=780:970）有 132 个原始雷达投影、957 个先验候选，其中 952 个掩码支持为零，筛选后有 788 个扩散投影点。它证明候选不受分割漏检阻断；**矩形内也包含背景**，不能据点数宣称自行车几何正确。01487 是训练帧，只用于可视化诊断。

在 07496 单帧固定 4 次抽样时，4/8/16 步的扩散 MAE 分别为 6.80/6.87/6.90 m；该差异很小，不应据此确定通用采样步数。下一步先解决代理分布复制和横向几何监督缺失，再评估检测 AP。比较任何生成方法时，应同时固定候选、点数预算和可用的输入模态。

图像失效压力测试可在同一 07496 候选上加 `--blank-image-condition`，把 RGB 块及掩码条件置零。这样基础/扩散 MAE 为 6.50/6.70 m，正常图像为 6.78/6.87 m；但“原始雷达＋筛选后扩散点”的 2D+2m 覆盖由 392 降到 346 个 LiDAR 回波。这个单帧合成遮挡测试证明雷达路径可以运行，**不证明真实过曝下的检测鲁棒性**。

```bash
OMP_NUM_THREADS=4 "$PY" diffusion_test/evaluate_radar_prior_diffusion.py \
  --frame 07496 --checkpoint test_data_dif/checkpoints/radar_prior_proxy_v3.pt \
  --radar-root test_data_dif/radar_5frames --lidar-root test_data_dif/lidar \
  --mask-file test_data_dif/masks/07496.npz --blank-image-condition \
  --output-prefix test_data_dif/plots/radar_prior_proxy_v3_07496_blank_image \
  --steps 8 --draws 4 --device cpu
```
