# VoD 雷达虚拟点 diffusion 快速验证

## 三组同点消融：单锚点、全实例雷达、联合扩散

新增的 `instance_depth_data.py` 直接读取原始雷达和实例掩码，把实例内**全部雷达点**提供给每组候选；LiDAR 只在同一实例掩码内配对训练标签，不使用 RHGM，也不设旧版 `|log(z_LiDAR/z_anchor)| <= 0.4` 门限。训练同时使用扩散噪声损失、对数深度残差损失和 LiDAR 米制深度损失；后者将恢复的深度 `z_anchor * exp(x0_hat)` 与 LiDAR 深度直接比较，并用 `alpha_bar` 减弱高噪声步骤的权重。三个模型共用候选特征、RGB patch、训练点、去噪日程与训练轮数：

| `--model` | 全实例雷达注意力 | 候选之间联合去噪 |
|---|---|---|
| `anchor_pointwise` | 否，仅最近单锚点 | 否 |
| `radar_pointwise` | 是 | 否 |
| `radar_joint` | 是 | 是，每组最多 `--group-size` 个候选 |

当前仅有的手工掩码可做跨帧接口检查。训练帧 `00544` 为 bicycle；`00000` 的手工掩码存为 car，但图像和数据标注对应的是 truck，标签需要修正。该检查**不能**证明泛化增益。三组必须使用相同 `--seed`、候选数、分组大小、采样步数和采样次数：

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
for MODEL in anchor_pointwise radar_pointwise radar_joint; do
  $PY diffusion_test/train_instance_depth.py \
    --train-pair 00544 diffusion_test/masks/00544_grabcut.npz \
    --model "$MODEL" --output "diffusion_test/instance_${MODEL}_metric_00544.pt" \
    --points-per-mask 512 --group-size 64 --epochs 5 --batch-size 2 \
    --metric-loss-weight 0.5 --seed 42
  $PY diffusion_test/export_instance_depth.py --frame 00000 \
    --mask-file diffusion_test/masks/00000_grabcut.npz \
    --checkpoint "diffusion_test/instance_${MODEL}_metric_00544.pt" \
    --output-dir "diffusion_test/exports/ablation_metric_${MODEL}_val00000" \
    --points-per-mask 512 --draws 2 --steps 8 --seed 42 --overwrite
done
$PY diffusion_test/compare_instance_ablations.py --frame 00000 \
  --mask-file diffusion_test/masks/00000_grabcut.npz \
  --anchor-dir diffusion_test/exports/ablation_metric_anchor_pointwise_val00000 \
  --radar-dir diffusion_test/exports/ablation_metric_radar_pointwise_val00000 \
  --joint-dir diffusion_test/exports/ablation_metric_radar_joint_val00000 \
  --output-prefix diffusion_test/plots/instance_ablation_metric_val00000_3px \
  --pixel-radius 3
```

比较脚本在评估前断言三组的 512 个候选像素、锚点深度、实例索引**逐项相同**；同实例、3 px 内共有 138 个 LiDAR 配对点。下表 MAE 计算在全部 138 个固定点上，即使生成点超出检测范围也计入；导出数量单独报告。

| 方法 | 深度 MAE（m） | 实际可导出点／512 |
|---|---:|---:|
| 原始雷达锚点 | 10.90 | — |
| 单锚点＋逐点扩散 | 22.13 | 43 |
| 全实例雷达＋逐点扩散 | 22.10 | 56 |
| 全实例雷达＋联合扩散 | 15.81 | 48 |

1 px 口径仅有 14 个配对点；[3 px 逐点 CSV](plots/instance_ablation_metric_val00000_3px.csv)和[汇总 JSON](plots/instance_ablation_metric_val00000_3px.json)保留了全部预测深度与导出标记。[旧损失的汇总](plots/instance_ablation_val00000_3px.json)仅供回顾，不能与新 checkpoint 混用。新增米制损失后，联合扩散在这一次试跑中 MAE 降至 15.81 m，但仍高于原始锚点；大多数点也未落入检测范围。后续需要多个同类训练与验证帧、可靠实例掩码，并在多随机种子下复验。

## 不依赖 RHGM 的图像条件路径与 LiDAR 深度校验

`image_depth_data.py` 现在直接读取原始雷达 `.bin`，用实例掩码给落入掩码的雷达点分配类别，并在掩码内采样候选像素。训练目标是 `log(z_LiDAR/z_雷达锚点)`；推理只使用雷达、图像、分割掩码和模型权重。旧 `image_depth_*.pt` 与 `depth_diffusion.pt` 不兼容这条独立路径，须重新训练。`evaluate_image_depth.py` 将生成点和同类别掩码内的最近 LiDAR 投影点配对，报告 MAE、RMSE、AbsRel、深度偏差及雷达锚点对照；评估不使用 RHGM，也不以深度差筛掉坏预测。

当前仓库只有两帧手工 GrabCut 掩码。下面训练于官方 train 帧 `00544`，评估于官方 val 帧 `00000`：

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/train_image_depth.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_grabcut.npz \
  --output diffusion_test/image_depth_independent_00544.pt \
  --points-per-mask 512 --max-candidates 512 --epochs 10 --batch-size 64
$PY diffusion_test/export_image_depth.py --frame 00000 \
  --mask-file diffusion_test/masks/00000_grabcut.npz \
  --checkpoint diffusion_test/image_depth_independent_00544.pt \
  --output-dir diffusion_test/exports/image_depth_independent_val00000 \
  --points-per-mask 2048 --samples-per-pixel 4
$PY diffusion_test/evaluate_image_depth.py --frame 00000 \
  --mask-file diffusion_test/masks/00000_grabcut.npz \
  --diffusion-dir diffusion_test/exports/image_depth_independent_val00000 \
  --output-prefix diffusion_test/plots/image_depth_independent_val00000
```

这次跨帧检查在 3 px 半径内匹配到 395/1128 个候选点：diffusion MAE 12.05 m，原始雷达锚点 MAE 8.22 m；缩到 1 px 仅有 39 点，diffusion MAE 12.60 m，锚点 7.21 m。训练掩码类别是 bicycle，验证掩码类别是 car，且两者都由手工 GrabCut 产生；这说明目前单帧模型在此检查中效果差，不能当作正式多帧泛化实验。

以下旧的四列图和收缩扫描使用了 RHGM 候选或 RHGM 基线，只用于回顾旧实验；不能作为独立 diffusion 方法的性能证据。

## 训练集 10 帧四列图像投影对比

以下命令将官方 train split 的前 10 帧（`00544`—`00553`）画成 10 张四列**真实相机图像投影图**：原始雷达、原始 LiDAR、RHGM 虚拟点、深度 diffusion 虚拟点。各列使用同一帧的相机图片。雷达、RHGM、diffusion 使用雷达标定投影，LiDAR 使用 LiDAR 标定投影；只显示在图像视野内且相机深度为正的点。比较 RHGM 与 diffusion 虚拟点时，先对两者使用相同的检测空间范围；原始 radar/LiDAR 两列则保留视野内的原始点。后两列叠加黄色原始雷达点，标题中的数量为图像内可见的点数。这里的 diffusion 是已经训练的 `depth_diffusion.pt`，采用 RHGM 候选像素和 LiDAR 深度监督，**不是**由 `segmentation_model/model_final_01a8ed.pkl` 新推理出的掩码所训练的图像条件模型。此组图不能用于评价新放入的分割权重。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/export_depth.py \
  --checkpoint diffusion_test/depth_diffusion.pt \
  --split train --max-frames 10 \
  --output-dir diffusion_test/exports/depth_diffusion_train10
$PY diffusion_test/compare_four_columns_image.py \
  --diffusion-dir diffusion_test/exports/depth_diffusion_train10 \
  --output-dir diffusion_test/plots/four_columns_image_train10
```

每帧输出一张 `{frame}_four_columns_image.png`，`summary.json` 记录原始和图像内可见的点数。命令可重复用于重新绘图；若要重新导出 diffusion，需要另给新目录，或在导出命令中加 `--overwrite`。另有 `compare_four_columns.py` 可绘制四列 BEV，使用相同雷达坐标范围。

## 固定口径的深度基线审计

`audit_depth_baseline.py` 对同一候选像素、同一类别配对 RHGM 和 diffusion；要求重投影像素差不超过 `0.001 px` 且附加属性一致。`--require-rhgm-in-range` 使两种虚拟点都处于四列图的检测范围。LiDAR 标签采用同一个最近投影点，默认要求距离不超过 `3 px` 且 `|log(z_LiDAR/z_anchor)| <= 0.4`。CSV 逐点记录 `z_anchor`、`z_rhgm`、`z_lidar`、`r0=log(z_rhgm/z_anchor)`、`rhat=log(z_diffusion/z_anchor)`；JSON 汇总数量、误差和 `r0` 是否接近零。对于重复的像素／类别键，审计会舍弃歧义项。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/audit_depth_baseline.py \
  --split train --max-frames 10 --require-rhgm-in-range \
  --diffusion-dir diffusion_test/exports/depth_diffusion_train10 \
  --output-prefix diffusion_test/plots/depth_baseline_audit_train10_inrange
$PY diffusion_test/audit_depth_baseline.py \
  --split val --max-frames 200 --require-rhgm-in-range \
  --diffusion-dir diffusion_test/exports/depth_diffusion \
  --output-prefix diffusion_test/plots/depth_baseline_audit_val200_inrange
```

仅用这组严格配对点比较误差；它们是所有虚拟点的稀疏子集。`r0` 非零时，不应把 RHGM 当作零修正基线；还要检查它是否继承了另一个同类别雷达点的深度。

## 单帧图像分割 + RGB 条件 diffusion

`segment_one.py` 将单帧前景实例掩码保存为 `masks[N,H,W]`、`classes[N]`、`scores[N]` 的 `.npz`。当前仓库已放入 Mask2Former 源码及 Cityscapes 实例分割 R50 权重 `segmentation_model/mask2former_r50/model_final_01a8ed.pkl`；按[官方模型库](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md)核对，它对应 R50 实例分割配置。另有 `segmentation_model/mask2former_swinL/model_final_dfa862.pkl`，对应 Swin-L 实例分割配置。下面的手工 GrabCut 命令仅保留作接口回归检查；类别由 `--class-id` 指定，不能作为 Mask2Former 的等价实验或算法效果证据。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/segment_one.py --backend grabcut --frame 00544 \
  --bbox 850 700 240 330 --class-id 7 \
  --output diffusion_test/masks/00544_grabcut.npz \
  --preview diffusion_test/plots/00544_grabcut.png
$PY diffusion_test/train_image_depth.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_grabcut.npz \
  --output diffusion_test/image_depth_independent_00544.pt \
  --points-per-mask 512 --max-candidates 512 --epochs 10 --batch-size 64
```

在装好 Mask2Former 运行依赖的环境中，从仓库根目录执行下面的命令生成正式掩码。`00544` 当前主要有自行车、行人和骑车人；先核对掩码边界，再扩大到多帧：

```bash
SEG_PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$SEG_PY diffusion_test/segment_one.py --backend mask2former --frame 00544 \
  --output diffusion_test/masks/00544_mask2former.npz \
  --preview diffusion_test/plots/00544_mask2former.png
$SEG_PY -c 'import numpy as np; d=np.load("diffusion_test/masks/00544_mask2former.npz"); print("classes", d["classes"], "scores", d["scores"], "pixels", d["masks"].sum((1,2)))'

PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/train_image_depth.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former.npz \
  --output diffusion_test/image_depth_mask2former_00544.pt \
  --points-per-mask 512 --max-candidates 512 --epochs 10 --batch-size 64
$PY diffusion_test/export_image_depth.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former.npz \
  --checkpoint diffusion_test/image_depth_mask2former_00544.pt \
  --output-dir diffusion_test/exports/image_depth_mask2former
```

更符合当前研究设计的是使用实例内**全部原始雷达点**参与注意力和同组候选联合扩散。下列命令只读取原始雷达、图像、Mask2Former 掩码和训练时的 LiDAR 深度；RHGM 仅在最后四列图中作为外部参照，不进入模型输入或监督：

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/train_instance_depth.py \
  --train-pair 00544 diffusion_test/masks/00544_mask2former.npz \
  --model radar_joint \
  --output diffusion_test/checkpoints/instance_radar_joint_mask2former_00544_smoke.pt \
  --points-per-mask 512 --group-size 64 --epochs 10 --batch-size 2
$PY diffusion_test/export_instance_depth.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former.npz \
  --checkpoint diffusion_test/checkpoints/instance_radar_joint_mask2former_00544_smoke.pt \
  --output-dir diffusion_test/exports/instance_radar_joint_mask2former_00544_smoke \
  --points-per-mask 512 --draws 2 --steps 8
$PY diffusion_test/evaluate_image_depth.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former.npz \
  --diffusion-dir diffusion_test/exports/instance_radar_joint_mask2former_00544_smoke \
  --output-prefix diffusion_test/plots/instance_radar_joint_mask2former_00544_smoke
$PY diffusion_test/compare_four_columns_image.py --frames 00544 \
  --diffusion-dir diffusion_test/exports/instance_radar_joint_mask2former_00544_smoke \
  --output-dir diffusion_test/plots/four_columns_mask2former_00544_smoke
$PY diffusion_test/compare_four_columns.py --frames 00544 \
  --diffusion-dir diffusion_test/exports/instance_radar_joint_mask2former_00544_smoke \
  --output-dir diffusion_test/plots/four_columns_mask2former_00544_bev_smoke
```

本次 `00544` 的 Mask2Former 输出有 12 个实例，其中 11 个含雷达点，共关联 60 个原始雷达点。每实例采样 512 个像素得到 5,632 个候选；导出 5,360 个检测范围内虚拟点。3 px 同实例 LiDAR 配对的 1,980 点上，diffusion/锚点 MAE 分别为 8.43/12.77 m，但中位绝对误差分别为 5.50/1.08 m，只有 36.7% 的点改善。1 px 的 268 个配对点上仍是均值改善、中位数变差。鸟瞰图仍有明显视线方向的射线，不能据此声称几何质量已改善。`00544` 同时参与训练与这次 LiDAR 配对检查；误差只验证接口和几何流程，不能当成泛化效果。下一阶段应为多帧 train/val 生成同来源的真实掩码，并在未训练帧上评价。

### Swin-L 单帧对照（00544）

作者 `hybrid_pts/hybrid_radar_pts_vod.py` 默认配置/权重指向 Cityscapes Swin-L 实例模型。这里使用同型号权重和 `0.3` 保存门限，为 diffusion 重新生成全图掩码；RHGM 栏仍读取已归档的作者点云。两栏都限制在同一检测范围，并在深度对照时只使用同一 Swin-L 掩码中的 LiDAR 投影点。归档 RHGM 点云的原始掩码没有保存，且作者代码设置图像高为 516，不能把此试验称为逐像素完全相同的分割输入。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
OMP_NUM_THREADS=8 $PY diffusion_test/segment_one.py --frame 00544 \
  --config segmentation_model/mask2former_swinL/maskformer2_swin_large_IN21k_384_bs16_90k.yaml \
  --weights segmentation_model/mask2former_swinL/model_final_dfa862.pkl \
  --threshold 0.3 --device cpu \
  --output diffusion_test/masks/00544_mask2former_swinL_t03.npz \
  --preview diffusion_test/plots/00544_mask2former_swinL_t03.png
OMP_NUM_THREADS=4 $PY diffusion_test/train_instance_depth.py \
  --train-pair 00544 diffusion_test/masks/00544_mask2former_swinL_t03.npz \
  --model radar_joint \
  --output diffusion_test/checkpoints/instance_radar_joint_swinL_00544_t03_smoke.pt \
  --points-per-mask 512 --group-size 64 --epochs 10 --batch-size 2 --device cpu
OMP_NUM_THREADS=4 $PY diffusion_test/export_instance_depth.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former_swinL_t03.npz \
  --checkpoint diffusion_test/checkpoints/instance_radar_joint_swinL_00544_t03_smoke.pt \
  --output-dir diffusion_test/exports/instance_radar_joint_swinL_00544_t03_smoke \
  --points-per-mask 512 --draws 2 --steps 8 --device cpu
$PY diffusion_test/compare_four_columns_image.py --frames 00544 \
  --diffusion-dir diffusion_test/exports/instance_radar_joint_swinL_00544_t03_smoke \
  --output-dir diffusion_test/plots/four_columns_swinL_00544_t03_smoke
$PY diffusion_test/compare_same_lidar_pixels.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former_swinL_t03.npz \
  --diffusion-dir diffusion_test/exports/instance_radar_joint_swinL_00544_t03_smoke \
  --output-prefix diffusion_test/plots/same_lidar_swinL_00544_t03_smoke
```

Swin-L 得到 18 个实例，其中 15 个分配到原始雷达点，覆盖 78 个原始雷达点；R50 的 `0.3` 掩码只覆盖 60 个。四列图中 RHGM/diffusion 可见虚拟点分别为 4,606/7,218。以相同 3 px 范围内的 580 个 LiDAR 目标做深度对照，RHGM/diffusion MAE 为 6.02/7.08 m，中位绝对误差为 1.07/4.53 m；diffusion 在 32.1% 目标上误差更小。1 px 时只有 26 个共同目标，样本过少。这里的 diffusion 权重在 `00544` 本帧训练，结果仅是单帧诊断，不能当独立验证集表现。两种方法的候选像素不同；`compare_same_lidar_pixels.py` 对齐的是 LiDAR 目标和当前掩码实例，不是逐点相同的候选。

上述 7.08 m 是旧导出器使用 2 次采样和 `torch.median` 的结果；偶数次采样时该函数选择较低的中间值，造成额外的低深度偏差。导出器现用真正的 50% 分位数。固定原先的 580 个 LiDAR 目标，改成 8 步、8 次采样及修正后的分位数，diffusion MAE/中位绝对误差降到 5.33/3.92 m，深度偏差从 -3.46 m 降到 -0.21 m；RHGM 仍是 6.02/1.07 m。单独把步数提高到 16、保持 2 次采样没有改善 MAE，说明本次主要收益来自增加采样次数。新导出命令：

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/export_instance_depth.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former_swinL_t03.npz \
  --checkpoint diffusion_test/checkpoints/instance_radar_joint_swinL_00544_t03_smoke.pt \
  --output-dir diffusion_test/exports/instance_radar_joint_swinL_00544_t03_quantile8 \
  --points-per-mask 512 --draws 8 --steps 8 --device cpu
$PY diffusion_test/compare_same_lidar_pixels.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former_swinL_t03.npz \
  --diffusion-dir diffusion_test/exports/instance_radar_joint_swinL_00544_t03_quantile8 \
  --output-prefix diffusion_test/plots/same_lidar_swinL_00544_t03_quantile8
```

### 类别配对半径与原始雷达锚点回退

`train_instance_depth.py` 支持重复 `--class-pixel-radius CLASS=PIXELS`；未指定类别沿用 `--pixel-radius`。例如把 person/rider/motorcycle/bicycle 的 LiDAR 配对半径设为 2 px，car/truck/bus/train 保持 3 px。00544 帧同一批 7,680 候选中，3 px 统一配对得到 2,716 条标签，细目标改为 2 px 后得到 1,424 条。半径缩小会减少可能跨前后景的误配，也会减少训练标签；应在多帧训练和独立验证帧上检验。此命令会**重新训练**新模型；旧 `...swinL_00544_t03_smoke.pt` 不会自动获得新配对标签。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/train_instance_depth.py \
  --train-pair 00544 diffusion_test/masks/00544_mask2former_swinL_t03.npz \
  --model radar_joint \
  --output diffusion_test/checkpoints/instance_radar_joint_swinL_00544_class_radius2.pt \
  --pixel-radius 3 --class-pixel-radius person=2 \
  --class-pixel-radius rider=2 --class-pixel-radius motorcycle=2 \
  --class-pixel-radius bicycle=2 \
  --points-per-mask 512 --group-size 64 --epochs 10 --batch-size 2 --device cpu
```

已运行的回退 v1 **不重训**，仍使用旧 checkpoint。每个候选取 8 次扩散采样的真实中位残差 `r`，计算样本标准差 `s`，再用 `α = exp(-s/0.5) × min(1, 0.5/|r|)` 与原始雷达锚点插值：`z = z_anchor × exp(αr)`；`r=0` 时第二项按 1 处理。该步骤不读取 LiDAR 或 RHGM。导出的 `.pkl.npy` 同时记录原始深度、回退深度、`s`、`α`，便于逐点审计。

```bash
$PY diffusion_test/export_instance_depth.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former_swinL_t03.npz \
  --checkpoint diffusion_test/checkpoints/instance_radar_joint_swinL_00544_t03_smoke.pt \
  --output-dir diffusion_test/exports/instance_radar_joint_swinL_00544_t03_fallback_v1 \
  --points-per-mask 512 --draws 8 --steps 8 \
  --fallback-uncertainty-scale 0.5 --fallback-max-log-correction 0.5 --device cpu
$PY diffusion_test/evaluate_image_depth.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former_swinL_t03.npz \
  --diffusion-dir diffusion_test/exports/instance_radar_joint_swinL_00544_t03_fallback_v1 \
  --output-prefix diffusion_test/plots/instance_radar_joint_swinL_00544_t03_fallback_v1
$PY diffusion_test/compare_same_lidar_pixels.py --frame 00544 \
  --mask-file diffusion_test/masks/00544_mask2former_swinL_t03.npz \
  --diffusion-dir diffusion_test/exports/instance_radar_joint_swinL_00544_t03_fallback_v1 \
  --output-prefix diffusion_test/plots/same_lidar_swinL_00544_t03_fallback_v1
$PY diffusion_test/compare_four_columns_image.py --frames 00544 \
  --diffusion-dir diffusion_test/exports/instance_radar_joint_swinL_00544_t03_fallback_v1 \
  --output-dir diffusion_test/plots/four_columns_swinL_00544_t03_fallback_v1
```

回退改变可导出的 3D 点，因此新旧导出在共同 RHGM/LiDAR 目标上的覆盖不同。固定新旧回退都覆盖的 550 个 LiDAR 目标，未回退/回退后的 MAE 为 5.23/5.59 m，中位绝对误差为 3.87/2.52 m，RHGM 的 MAE/中位绝对误差为 5.91/1.09 m。这是单帧训练点上的诊断，不能用它选定可泛化的回退参数。

| 命令 | 主要输入 | 主要输出 |
|---|---|---|
| `segment_one.py` | 原图、Mask2Former 配置/权重 | `masks/00544_mask2former_swinL_t03.npz`：实例布尔掩码、类别、置信度；`plots/00544_mask2former_swinL_t03.png`：掩码预览 |
| `train_instance_depth.py` | 原始 radar、图像、掩码、训练 LiDAR | `checkpoints/*.pt`：模型权重与训练参数；只训练时用 LiDAR |
| `export_instance_depth.py` | 原始 radar、图像、掩码、`.pt` | `exports/<实验名>/00544.pkl.npy`：虚拟/真实点、所有候选像素与预测深度；回退实验还保存原预测和回退权重 |
| `evaluate_image_depth.py` | 导出点、掩码、LiDAR | `plots/<前缀>.csv`：逐候选深度误差；`.json`：diffusion 与雷达锚点汇总 |
| `compare_same_lidar_pixels.py` | RHGM/扩散导出点、掩码、LiDAR | `plots/<前缀>.csv/.json`：同一 LiDAR 目标上的逐点/汇总对照 |
| `compare_four_columns_image.py` | 原图、radar、LiDAR、RHGM/扩散点 | `plots/<目录>/00544_four_columns_image.png` 与 `summary.json`：四列投影图与点数 |
| `compare_four_columns.py` | radar、LiDAR、RHGM/扩散点 | `plots/<目录>/00544_four_columns.png` 与 `summary.json`：四列鸟瞰图与点数 |

上述命令中的 `--output` 是完整文件路径，`--output-dir` 是输出目录，`--output-prefix` 会生成同名前缀的 `.csv` 和 `.json`。导出文件已存在时需加 `--overwrite` 或使用新目录，以免覆盖旧实验。

图像分支为掩码候选像素提取 `11×11` RGB patch，并与掩码内的原始雷达锚点一起输入轻量 CNN + 扩散去噪器。`00544` 属于官方 train；本次 512 候选像素中有 159 个符合门限的 LiDAR 深度标签。单帧训练只能做接口检查；正式评估需要多帧分割掩码，在官方 train 训练、独立 val 校验。

下面保留两条较早的快速基线。A 使用 LiDAR 深度监督但没有输入 RGB；B 是雷达邻域的 3D 几何补全。B 的 MLP 结果不能作为上面图像条件 diffusion 或 A 的公平对照。

## A. LiDAR 深度监督（无 RGB 的旧基线）

现有 `.pkl.npy` 没有保存完整分割掩码，但 `virtual_points` 保留了原作者在掩码中采样的图像候选像素及其类别。A 只把 RHGM 虚拟点**投影回像素，取像素位置与类别**；它不使用这些虚拟点的 3D 深度作为训练目标或生成结果。将同一类别的真实雷达点投影到图像，取最近的雷达锚点作为深度先验。训练时用稀疏 LiDAR 投影深度监督候选像素的 `log(LiDAR深度 / 雷达锚点深度)`，默认要求像素距离不超过 3 px 且深度比例在指定范围内。导出时只用雷达、候选像素、类别和模型，预测深度并反投影到雷达坐标系。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/train_depth.py --output diffusion_test/depth_diffusion.pt \
  --train-frames 300 --val-frames 30 --batch-size 64 --epochs 10
$PY diffusion_test/export_depth.py --checkpoint diffusion_test/depth_diffusion.pt \
  --output-dir diffusion_test/exports/depth_diffusion
$PY diffusion_test/visualize.py --frame 00000 \
  --diffusion-dir diffusion_test/exports/depth_diffusion \
  --output diffusion_test/plots/00000_depth_compare.png
```

`train_depth.py` 仅从官方 train 划分训练与内部验证帧；`export_depth.py` 默认导出完整官方 val，**不读取 val LiDAR**。输出仍是 HGSFusion 可读取的 15 列虚拟点格式。此路径只利用类别和候选像素，并未提取图像纹理特征；LiDAR 投影也只能提供稀疏深度标签，局部遮挡或跨实例的匹配可能产生噪声。真正独立于 RHGM 的实现还需重新保存分割掩码或候选像素，而非从 RHGM 文件恢复它们。

### 导出后先做深度筛选

`evaluate_depth.py` 使用**未参与训练**的官方 val LiDAR，仅在 RHGM 和 diffusion 都有输出、且 LiDAR 投影落在同一候选像素附近的位置做配对评估。默认先评估 50 帧；`--max-frames 0` 评估完整 val。它报告平均和中位绝对深度误差，单位为米：

```bash
$PY diffusion_test/evaluate_depth.py \
  --diffusion-dir diffusion_test/exports/depth_diffusion \
  --max-frames 200 --output diffusion_test/plots/depth_eval_200.json
```

评估标签会过滤与雷达锚点深度相差过大的 LiDAR 点，因此该筛选对雷达锚点有偏向；不能用它单独证明检测性能。还应观察点数：新模型的候选像素可能因没有同类雷达锚点或反投影出检测范围而减少。若逐像素采样方差太大，可用 `export_depth.py --samples-per-pixel 4` 对四次采样的深度修正取平均，再在相同像素上重测。比较检测 AP 时还需要训练完成的检测器 checkpoint 和可用 GPU。

## B. 雷达邻域 3D 几何补全（旧快速基线）

这条路径用现有 RHGM 文件中的 `real_points` 作为带类别的雷达种子；**不读取 RHGM 的 `virtual_points` 作为监督**。仅在训练阶段把训练集 LiDAR 经标定变换到雷达坐标系，取每个种子 2 m 内最近的 8 个 LiDAR 点，监督一个直接预测偏移的 MLP 或扩散噪声预测网络。导出验证集时只用雷达种子和模型。它与 A 的目标不同。

### 环境与训练

在仓库根目录运行；默认路径是本仓库的 VoD 数据目录。此机器的 `hgsfusion` 环境有 PyTorch、NumPy 和 SciPy。先用 300 个训练帧做初筛：

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/train.py --method mlp --output diffusion_test/mlp.pt
$PY diffusion_test/train.py --method diffusion --output diffusion_test/diffusion.pt
```

`--train-frames`、`--val-frames`、`--max-seeds`、`--epochs` 可调。这里的验证帧从官方 **train** 划出，只用于选择模型；训练代码不读取官方 val LiDAR。模型很小，`--device cpu` 也能跑通。若实际运行时显存紧张，用 `--batch-size 64`。

### 导出对照

三个新方法应使用相同 `--k` 和 `--max-points`。MLP 和 diffusion 的 `k` 在训练 checkpoint 中固定，Gaussian 通过 `--k` 指定。下面均为每个种子 8 点、每帧最多 2048 点；越出检测范围的采样点退回对应雷达种子位置，保证三种新方法使用相同点数：

```bash
$PY diffusion_test/export.py --method gaussian --k 8 --output-dir diffusion_test/exports/gaussian
$PY diffusion_test/export.py --method mlp --checkpoint diffusion_test/mlp.pt --output-dir diffusion_test/exports/mlp
$PY diffusion_test/export.py --method diffusion --checkpoint diffusion_test/diffusion.pt --steps 8 --output-dir diffusion_test/exports/diffusion
```

每个输出文件是 `{frame_id}.pkl.npy`，含 `virtual_points` 和 `real_points` 两个 15 列数组，可直接被 HGSFusion 数据集读取。导出默认覆盖完整 val split；`--max-frames 20` 仅供格式检查，不能用于完整 AP 评测。重复导出到同一目录须加 `--overwrite`。

## 冻结检测器初筛

需要一个已训练的 HGSFusion checkpoint。先确认本机 checkpoint 的实际路径，下面以 `$CKPT` 表示：

```bash
CKPT=/path/to/checkpoint_epoch_25.pth
$PY tools/test.py --cfg_file tools/cfgs/hgsfusion/hgsfusion_vod.yaml --ckpt "$CKPT" --batch_size 1 --workers 0 --set DATA_CONFIG.VIRTUAL_POINT_PREFIX "$(pwd)/diffusion_test/exports/depth_diffusion"
```

先和原配置的 RHGM 路径比较。若比较 A 的 diffusion 与 MLP，MLP 也必须在**相同的候选像素和 LiDAR 深度标签**上训练；上面 B 的 `mlp.pt` 不能充当这个对照。记录同一验证集、同一 checkpoint 下 Car/Pedestrian/Cyclist 的 AP 和推理时间。**冻结检测器的 AP 只用于快速筛选**：该检测器原本在 RHGM 点分布上训练，公平结论需要对各方案用相同预算重训检测器。

B 的训练目标是雷达种子附近的 LiDAR 几何，并未严格判定 LiDAR 点是否属于同一目标实例；背景或邻近目标可能混入。这个实验能先回答“3D 几何补全是否值得继续投入”，但不能单凭它证明实例级雷达点致密化优于现有方法。

## 点云可视化

先按 A 或 B 训练并导出 diffusion 文件，再画同一帧 RHGM 与 diffusion 对照图。图中包括相同坐标范围的全景 BEV、自动选择密集雷达种子的局部 BEV，以及相机图像上的投影；黑点（图像中黄色）是两种方法共用的真实前景雷达点。

```bash
$PY diffusion_test/visualize.py --frame 00000 \
  --diffusion-dir diffusion_test/exports/depth_diffusion \
  --output diffusion_test/plots/00000_compare.png
```

可加 `--class-id 2` 只看类别通道 2，或 `--center 20 -5 --radius 5` 指定局部区域。`--match-count` 会随机抽样到相同虚拟点数量，便于比较空间分布；不加则显示两种方法实际输出的点数。图像只说明几何分布，效果是否提升仍应看同一设置下的检测 AP。
