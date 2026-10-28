# 2026-10-27：关闭图像深度分支的控制实验

按用户确认的方案，当前主配置`tools/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend.yaml`设置`ImageVFE.USE_DEPTH=False`，恢复上一版图像F2V检测路径。

删除与上一轮图像深度分支一起引入的六项配置：`FFN.DEPTH_TARGET_SOURCE`、`FFN.DEFER_FRUSTUM`、`FFN.LOSS.ARGS.sparse_valid_only`、`F2V.FACTORIZED_DEPTH`、`F2V.DEPTH_CHANNEL_CHUNK`、`F2V.IMAGE_FLIP_AWARE`。只改变USE_DEPTH会触发构造检查和后端一致性检查，因此需要成组恢复。这不是只取消深度加权、保留图像深度辅助loss的版本。

深度分类器不执行前向，不计算图像深度Focal，不以深度概率加权图像特征。原FFN.LOSS配置保留供模块构造兼容，但不参与当前总loss。通用ResNet/DeepLab图像预训练、多尺度图像特征、原F2V、DSM/SE和检测头保留。

扩散随机初始化、雷达条件＋扩散状态Q/局部图像K/V、固定射线约束、LiDAR残差x0、直接/S1/表面监督、参考深度头直接监督、连续质量Reader、前景真实测量语义副本、Doppler/RCS处理均保留。参考头和Reader的LiDAR监督与ImageVFE.USE_DEPTH无关。

总损失：`检测 + 原occupancy + 扩散noise/几何（含参考头监督） + Reader质量BCE`。

四卡启动：

```bash
cd /home/zhangyan/code/hgsfusion-research
TRAIN_GPUS=0,1,2,3 bash tools/research/run_diffusion_shared_reader_full.sh
```

每卡batch=1、总batch=4、25epochs、AMP、SyncBN、相同OneCycle日程；训练后仍只评估epoch15–25。默认新目录：

```text
output/cfgs/hgsfusion/hgsfusion_vod_diffusion_shared_reader_hgsfusion_backend/
  diffusion_shared_reader_scratch_no_image_depth_ref_full_<时间戳>/
```

从新初始化和新优化器训练，不用上一轮开启深度的checkpoint续训。历史已训练实验文件不变；重新评估历史权重时应使用其保存的配置，不能用已关闭深度的当前配置。

训练入口仍检查全训练5139/验证1296帧、所有前景真实点缓存、随机初始化和后端一致性。图像模块源文件现在在USE_DEPTH=False时也写入快照，保证关闭分支后的实际FFN/F2V实现可追溯。

相关26项CPU测试通过，覆盖原后端契约、历史图像深度配置兼容、连续Reader监督、随机扩散、cross-attention反传和参考头监督。配置/缓存检查与训练命令dry-run通过。当前GPU均被占用，没有重复运行真实数据GPU检查，也未启动全量训练。

检查记录位于`output/test/1027/no_image_depth/`。
