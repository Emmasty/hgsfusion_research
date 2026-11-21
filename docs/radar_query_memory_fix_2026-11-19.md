# Radar Query 续训 OOM 定位与修复

日期：2026-11-19。分支：`research/radar_query_gate`。

## 定位证据

历史运行 `radar_query_gate_full_20261119-000716` 的续训在第一次 backward 申请
776 MiB 时失败。该运行使用四张 RTX 2080 Ti、每卡 batch 1、AMP、4 步扩散，
加载 `latest_model.pth`，保存状态为 epoch=1、iteration=1765。

仅阅读异常中的 `allocated/reserved` 不能确认 Query 消耗了数 GiB。
同一 checkpoint、同一单卡输入的 Query 开关对照中，活跃张量峰值分别为
5780.22/5725.40 MiB，增量约 55 MiB；两者均能完成一步。

为模拟历史报错中的 allocator 外显存占用，诊断进程额外通过 CUDA runtime
分配并持有 2800 MiB，不计入 PyTorch allocator。旧实现重现了：

```text
CUDA out of memory. Tried to allocate 776.00 MiB
4.89 GiB already allocated; 536.75 MiB free; 6.12 GiB reserved
```

关闭 NaN 检查的 autograd anomaly 定位指向 `SliceBackward0`，对应
`Conv2DCollapse.collapse_in_channel_chunks` 中的：

```python
voxel_features[:, channel_start:channel_end].flatten(1, 2)
```

输入体素为 `[1,128,31,320,320]`，FP16 整张梯度为 775 MiB。
逐块索引会产生独立切片的 backward，为每块构造完整输入尺寸的梯度并进行累加。
这种大块分配在剩余显存和 allocator 布局不利时失败。
历史额外占用的具体来源没有保留下来；受控压力复现确认了失败算子和分配机制，
不代表已经查明历史占用来自哪一个进程或库。

## 修改

1. `pcdet/models/backbones_3d/vfe/radar_occupancy_2d_v2.py`：
   对体素及卷积权重各调用一次 `split` 后处理各块。反向统一拼接分块梯度，
   避免逐块 `SliceBackward` 的整张梯度临时分配。
2. `pcdet/models/backbones_3d/vfe/image_vfe_modules/f2v/frustum_to_voxel_multi_scale.py`：
   将采样后的 1×1×1 卷积改为等价矩阵投影，先投影再交换 XYZ/ZYX 布局，
   减少 cuDNN 对大体素的临时缓冲和缓存压力。返回连续独立存储，保证 checkpoint
   输出可安全用于原有的累加过程。
3. `tools/train_utils/train_utils.py`：
   OOM 时增加 rank、设备、epoch、iteration、frame_id、全局空闲显存、allocator 外
   占用和 allocator 摘要。捕获后的内存统计已明确标为异常展开后的状态。

参数名称、形状、checkpoint 与优化器加载接口保持兼容。没有修改点数、图像尺寸、
体素分辨率、anchor、损失、采样步数或训练批量。

## 验证

- CPU 检查覆盖投影前向、输入/网格/权重/偏置梯度，以及分块 BEV 压缩的输出和梯度；
  包含 checkpoint、非连续输入和不能整除的分块。双精度对照容差为 1e-12。
- OOM 日志测试确认会输出具体帧及 allocator 信息，并保留原异常。
- 87 项相关 CPU 测试通过。
- 相同额外 2800 MiB 压力下，旧实现第一次 backward 失败；仅 split 修复及组合修复
  均能连续完成 3 步。
- 组合修复的单卡压力测试活跃张量峰值约 4998 MiB、预留约 6302 MiB。
  原实现正常单步对照的峰值约 5780 MiB、预留约 8608 MiB；这些是该次受控探测的
  数值，不代表所有帧或整轮的上界。
- 最终源码在四卡 DDP、每卡 batch 1、每卡 4 个 worker、每卡额外持有 2800 MiB
  的条件下，各 rank 均完成 3 步。四卡活跃张量峰值为 4.881～4.899 GiB，
  预留显存为 6.162～6.178 GiB。严格加载了原 checkpoint 的 1055 项模型状态及优化器、AMP 状态。

探测只在内存中更新诊断模型，不写入原实验的 checkpoint、配置或 manifest。
没有启动完整训练，也没有验证 AP。原运行的 source_snapshot 仍代表原启动时的代码；
续训使用当前工作区源码。

## 会话诊断文件

- `/tmp/probe_radar_query_oom.py`：有界单步/少步探测脚本。
- `/tmp/rq_oom_legacy_anomaly_pressure.log`：旧实现受控 OOM 和 forward traceback。
- `/tmp/rq_oom_split_only_pressure.log`：仅修复 BEV 切片的三步压力对照。
- `/tmp/rq_oom_both_fixed_pressure.log`：组合修复的三步压力对照。
- `/tmp/rq_oom_final_four_pressure.log`：最终四卡、4 worker、三步压力验证。
- `/tmp/rq_memory_final_suite.log`：CPU 测试记录。

`/tmp` 文件是本机会话临时证据；关键结果应以本文与对应源码为准。
