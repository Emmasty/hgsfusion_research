# Diffusion 小样本试验集

新增的雷达锚点代理残差扩散实验、留出集深度 MAE 与覆盖率见 [RADAR_PRIOR_PILOT.md](../diffusion_test/RADAR_PRIOR_PILOT.md)。

本目录从 **VoD 官方 train** 中用 `seed=42` 随机抽取 12 帧，并要求任意两帧的数字帧号至少相差 50。8 帧用于小样本训练，4 帧作为本试验的留出检查；这 4 帧**不是官方 val/test**。准确帧号和来源见 `manifest.json`。复制的是文件，不会改变原始数据。

| 分组 | 帧号 |
|---|---|
| 训练 | 01487、02326、03438、03666、06825、06976、08825、09571 |
| 留出检查 | 02466、03860、07496、08901 |

`radar_5frames/training/` 含图像、标定、7 列原始雷达、标签、位姿和归档 RHGM 点云；`lidar/training/` 含图像、标定、4 列原始 LiDAR、标签和位姿。两侧 `ImageSets/train.txt`、`val.txt` 是**本目录的局部划分**。`masks/`、`checkpoints/`、`exports/`、`plots/` 是试验输出。已在训练帧 01487 上验证 Swin-L 可生成 `masks/01487.npz` 和 `plots/01487_mask_preview.png`。

**掩码质检记录：**01487 的左侧自行车架在 `threshold=0.3` 下没有掩码；低阈值诊断发现一个 `bicycle` 掩码，分数仅 `0.103`，而且它合并了多辆自行车。07496 的右侧建筑被错分成一个 `truck` 掩码，分数 `0.561`，覆盖图像 12.2%，关联 73 个原始雷达点。可选的 `--class-threshold bicycle=0.1` 和 `--class-max-area-ratio truck=0.05` 已加入 `segment_one.py`；两张试验预览分别保存为 `plots/01487_class_qc_diagnostic.png` 和 `plots/07496_class_qc_diagnostic.png`，原掩码未覆盖。它们是诊断参数，不应根据这两张图直接定为全数据集参数；07496 已参与参数观察，不能再当作完全未见过的最终验证帧。尤其是合并多辆自行车的一个掩码不满足当前“实例内雷达点属于同一物体”的训练假设。

**01487 局部裁剪诊断：**`segment_one.py --inference-roi X Y W H` 可裁剪图像推理，再将掩码放回整图坐标。自行车区域用 `350 650 500 400`、阈值 `0.05` 推理得到两个重叠的 bicycle 掩码，分数 `0.064`、`0.385`；在 x=450:750、y=780:970 区域的并集覆盖 23,279 像素及 73 个投影雷达点。整图阈值 `0.05` 只得到一个合并掩码，覆盖 18,947 像素及 51 个投影雷达点；整图阈值 `0.3` 则无该区域的 bicycle 掩码。局部裁剪提高了覆盖和部分预测分数，但仍没有可靠地分开每辆车，不能直接把这两个重叠掩码作为独立实例训练。诊断输出为 `masks/01487_bike_roi_t005_diagnostic.npz` 和 `plots/01487_bike_roi_t005_diagnostic.png`。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
OMP_NUM_THREADS=8 "$PY" diffusion_test/segment_one.py --frame 01487 \
  --image-root test_data_dif/lidar \
  --config segmentation_model/mask2former_swinL/maskformer2_swin_large_IN21k_384_bs16_90k.yaml \
  --weights segmentation_model/mask2former_swinL/model_final_dfa862.pkl \
  --device cpu --inference-roi 350 650 500 400 --threshold 0.05 \
  --output test_data_dif/masks/01487_bike_roi_t005_diagnostic.npz \
  --preview test_data_dif/plots/01487_bike_roi_t005_diagnostic.png
```

`diffusion_test/audit_mask_support.py` 为每个掩码输出模型分数、面积、投影 radar/LiDAR 命中数和点密度、深度 P10/P50/P90、P90/P10 跨度及雷达与 LiDAR 的中位深度差。`plots/mask_support_diagnostic.csv/.json` 是 01487 低分提议和 07496 原掩码的完整质检报告；`plots/mask_support_radar_only.csv/.json` 不读取 LiDAR，可展示推理时可用的特征。这些文件**只作诊断，不自动接受/拒绝掩码**。例如左侧自行车架分数 0.103、51 个 radar 点、26.9 点/万像素、516 个 LiDAR 点，LiDAR 深度 P90/P10 为 2.28；建筑误检分数 0.561、73 个 radar 点、2.54 点/万像素、2016 个 LiDAR 点，LiDAR 深度 P90/P10 为 1.48。LiDAR 多或深度集中均不能证明类别正确。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
$PY diffusion_test/audit_mask_support.py \
  --pair 01487 test_data_dif/masks/01487_t005_diagnostic.npz \
  --pair 07496 test_data_dif/masks/07496.npz \
  --radar-root test_data_dif/radar_5frames --lidar-root test_data_dif/lidar \
  --output-prefix test_data_dif/plots/mask_support_diagnostic
```

以下命令在仓库根目录运行。先为全部 12 帧生成 Swin-L 掩码；CPU 推理需要时间，可以先用 `train.txt` 中一两帧试跑。

```bash
PY=/home/zhangyan/.conda/envs/hgsfusion/bin/python
ROOT=test_data_dif
while read -r FRAME; do
  [ -f "$ROOT/masks/$FRAME.npz" ] && continue
  OMP_NUM_THREADS=8 "$PY" diffusion_test/segment_one.py --frame "$FRAME" \
    --image-root "$ROOT/lidar" \
    --config segmentation_model/mask2former_swinL/maskformer2_swin_large_IN21k_384_bs16_90k.yaml \
    --weights segmentation_model/mask2former_swinL/model_final_dfa862.pkl \
    --threshold 0.3 --device cpu --output "$ROOT/masks/$FRAME.npz" \
    --preview "$ROOT/plots/${FRAME}_mask_preview.png"
done < "$ROOT/radar_5frames/ImageSets/train_val.txt"
```

掩码完成后，只把 `train.txt` 的 8 帧传给训练命令。细目标使用 2 px、其余类别使用 3 px LiDAR 配对半径；这个配置会生成**新 checkpoint**，与旧的单帧 checkpoint 分开。

```bash
TRAIN_ARGS=()
while read -r FRAME; do
  TRAIN_ARGS+=(--train-pair "$FRAME" "$ROOT/masks/$FRAME.npz")
done < "$ROOT/radar_5frames/ImageSets/train.txt"
OMP_NUM_THREADS=4 "$PY" diffusion_test/train_instance_depth.py \
  "${TRAIN_ARGS[@]}" --radar-root "$ROOT/radar_5frames" --lidar-root "$ROOT/lidar" \
  --model radar_joint --output "$ROOT/checkpoints/radar_joint_class2px.pt" \
  --pixel-radius 3 --class-pixel-radius person=2 --class-pixel-radius rider=2 \
  --class-pixel-radius motorcycle=2 --class-pixel-radius bicycle=2 \
  --points-per-mask 512 --group-size 64 --epochs 10 --batch-size 2 --device cpu
```

最后只对 `val.txt` 的 4 帧导出和评估。下列两种导出使用**同一个 checkpoint、候选种子和 8 次采样**；分别保留原预测与锚点回退预测，避免混淆训练改动和推理回退。四列图中的 RHGM 只作为外部对照，不参与 diffusion 的训练或推理。

```bash
while read -r FRAME; do
  for MODE in raw fallback; do
    FALLBACK_ARGS=()
    if [ "$MODE" = fallback ]; then
      FALLBACK_ARGS=(--fallback-uncertainty-scale 0.5 --fallback-max-log-correction 0.5)
    fi
    OMP_NUM_THREADS=4 "$PY" diffusion_test/export_instance_depth.py \
      --frame "$FRAME" --mask-file "$ROOT/masks/$FRAME.npz" \
      --checkpoint "$ROOT/checkpoints/radar_joint_class2px.pt" \
      --radar-root "$ROOT/radar_5frames" --image-root "$ROOT/lidar" \
      --output-dir "$ROOT/exports/$MODE" --points-per-mask 512 \
      --draws 8 --steps 8 --device cpu "${FALLBACK_ARGS[@]}"
    "$PY" diffusion_test/evaluate_image_depth.py \
      --frame "$FRAME" --mask-file "$ROOT/masks/$FRAME.npz" \
      --radar-root "$ROOT/radar_5frames" --lidar-root "$ROOT/lidar" \
      --diffusion-dir "$ROOT/exports/$MODE" \
      --output-prefix "$ROOT/plots/${FRAME}_${MODE}_depth"
    "$PY" diffusion_test/compare_same_lidar_pixels.py \
      --frame "$FRAME" --mask-file "$ROOT/masks/$FRAME.npz" \
      --radar-root "$ROOT/radar_5frames" --lidar-root "$ROOT/lidar" \
      --rhgm-dir "$ROOT/radar_5frames/training/mask_maskformer_with_label_k_1_gauss_k_4_uniform" \
      --diffusion-dir "$ROOT/exports/$MODE" \
      --output-prefix "$ROOT/plots/${FRAME}_${MODE}_vs_rhgm"
  done
done < "$ROOT/radar_5frames/ImageSets/val.txt"
```

输出对应关系：`masks/<帧>.npz` 是实例掩码，`checkpoints/*.pt` 是训练权重，`exports/<模式>/<帧>.pkl.npy` 是虚拟点和逐候选预测，`plots/<帧>_<模式>_depth.csv/.json` 是 diffusion 与原始雷达锚点对 LiDAR 的结果，`plots/<帧>_<模式>_vs_rhgm.csv/.json` 是同一 LiDAR 目标上的 RHGM 对照。四列相机图可用 `compare_four_columns_image.py` 指定 `--radar-root "$ROOT/radar_5frames" --lidar-root "$ROOT/lidar" --rhgm-dir ... --frames "$FRAME" --diffusion-dir "$ROOT/exports/$MODE" --output-dir "$ROOT/plots/four_columns_$MODE"` 生成。已有导出文件再次运行时须加 `--overwrite` 或换输出目录。
