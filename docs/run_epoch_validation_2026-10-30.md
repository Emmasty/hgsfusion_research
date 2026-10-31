# 训练期间逐轮验证

从本次代码修改之后启动的训练，默认在完成第 15 轮训练并保存 checkpoint 后立刻验证，随后训练第 16 轮；25 轮训练对应验证 epoch 15、16、…、25，共 11 次。训练结束后不重复验证这些轮次。

原逻辑是先完成全部训练，再通过 `repeat_eval_ckpt` 集中验证末尾 checkpoint。已经在运行的 Python 进程保持原逻辑，不修改其命令、源码快照或 run_manifest。

## 参数与入口

`tools/train.py` 新增默认参数：

```bash
--eval_start_epoch 15 --eval_interval 1
```

`run_s1_quality_full.sh` 及复用它的各全量训练入口已经显式传入这两个参数，原有启动命令可继续使用：

```bash
TRAIN_GPUS=0,1,2,3 bash tools/research/run_local_point_set_full.sh
```

`--eval_start_epoch 0` 可以恢复训练结束后集中验证的旧逻辑；此时 `--num_epochs_to_eval` 仍有效。恢复训练时按已完成的 epoch 编号继续判断，例如从 epoch 23 的完整 checkpoint 恢复，会在训练完 epoch 24、25 后各验证一次。

## 实现

- `tools/train_utils/train_utils.py`：每轮结束判断验证日程，先保存 checkpoint，再调用验证；即使常规 checkpoint 间隔较大，验证轮也会保存。
- `tools/train_utils/epoch_eval.py`：首次验证时建立验证 loader；保存和恢复 Python/NumPy/Torch RNG 以及模型各模块的训练模式；验证前后同步所有进程。学习率、优化器和 GradScaler 不在验证阶段更新。
- `tools/eval_utils/eval_utils.py`：直接复用训练的 DDP 包装，避免同一参数重复注册 DDP reducer；推理及 AP 算法保持原逻辑。
- `tools/train.py`：接入逐轮验证，跳过训练末尾的重复验证。
- 全量入口 manifest 新增 `evaluation_mode=after_each_training_epoch` 和 `evaluation_interval=1`，快照包含新验证模块和调用的评估代码。

## 输出

原来的结果目录保持为：

```text
<run>/eval/eval_with_train/epoch_15/val/
<run>/eval/eval_with_train/epoch_16/val/
...
```

包含原 `result.pkl`/预测文件及新增 `metrics.json`。训练主日志包含当轮的完整评估输出；返回的数值指标写入主 TensorBoard 的 `val/...` 标签，横轴为 epoch。当前 VoD 评估器返回哪些数值指标仍沿用现有实现，没有在本次修改中更换 AP 定义。

验证耗时分散在各训练轮之间，训练会在每轮验证结束后继续。FP32 验证、数据划分和点云生成设置沿用原评估路径。

## 检查

`tests/test_epoch_validation.py` 覆盖 15–25 的准确触发顺序、checkpoint 先保存、恢复训练、间隔与关闭选项、RNG/训练模式恢复、分布式前后 barrier、验证记录和 TensorBoard 标签。

`tools/research/smoke_epoch_validation.py` 使用两进程 CPU/Gloo 和合成模型，实际执行训练→分布式 `eval_one_epoch`→继续训练→再次验证，检查 DDP 复用、结果归并和参数同步；不使用正在训练的 GPU。

本次全部 153 项测试通过，两进程 CPU/Gloo 检查通过。检查报告和日志位于 `output/test/1030/epoch_validation_ddp/`。本次没有启动 GPU 训练或修改正在运行实验的输出。
