# 局部LiDAR表面教师 CUDA eigh 崩溃修复

用户报错来自 `diffusion_online/surface_teacher.py::_plane` 的 `torch.linalg.eigh(covariance)`。rank2抛出LinAlgError后，DDP停止其他rank，最终ChildFailedError是连带退出。

## 已复现的实际触发输入

失败实验：`s1_surface_quality_full_20261019-231909`。完整数据四卡、总batch4、原始初始化，约完成36次更新后失败；实验ckpt目录为空。

按相同数据采样和初始化设置做48步以内的短复现，在rank2再次捕获错误。实际失败输入保存在：

`output/test/1019/surface_eigh_fix/failure_rank2.pt`

- support XYZ形状 `[1,32,3]`，是最后一个小分块；坐标全部有限。
- 32个支持权重全部为0，有效支持数为0。
- 协方差形状 `[1,3,3]`，元素全部为0，无NaN/Inf。
- 原实现仍然调用CUDA float32特征值分解，当前环境的这个执行路径报非收敛。

零矩阵在数学上可以特征值分解，但没有可用于拟合平面的方向信息；这个候选原本就应直接拒绝。根因是数值/退化检查放在求解之后，而不是LiDAR整体损坏、检测loss爆炸或显存不足。此前只跑4步的短检查没有覆盖这个数据位置。

## 修改

- 在求解前检查正权重支持数量、有限值和非零协方差；支持不足的候选直接返回无效标志对应的inf残差，不进入求解器。
- 忽略零权重填充位置的坐标，避免0×NaN/Inf污染协方差。
- 以局部参考点中心化，FP64计算对称协方差并归一化尺度。
- 有效3×3矩阵使用CPU FP64 LAPACK（NumPy eigh），避免触发当前CUDA batched float32路径。这里只处理训练标签，没有通过分解反传梯度的需求。
- 若CPU批量求解也出现LinAlgError，逐候选重试；仍失败的候选不提供表面标签，其余候选继续。
- 原直接/S1损失、模型参数结构、几何门限与推理逻辑不变。跳过的是不可信表面标签，不是整帧或整个优化器更新。

CPU分解增加少量目标计算/设备同步开销；没有增加推理计算。

## 验证

回归覆盖实际失败形状的单个空候选、全零/重复/不足支持、非有限输入、单矩阵失败隔离，以及正常平面与训练梯度。完整回归67项通过。

实际捕获输入的CPU/GPU修复重放：`output/test/1019/surface_eigh_fix/replay.json`。

四卡完整采样前48步复查（未启动正式训练）的最终结果见同目录 `verification.json`。正式运行说明仍见 `run_s1_surface_quality_full_2026-10-19.md`。

失败实验没有可恢复的checkpoint，修复通过后可直接重新运行原脚本，自动创建新时间戳目录：

```bash
TRAIN_GPUS=0,1,2,3 bash tools/research/run_s1_surface_quality_full.sh
```
