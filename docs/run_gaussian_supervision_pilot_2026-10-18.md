# 高斯LiDAR监督小范围实验：代码、入口与运行方法

当前已实现老师、分项损失、固定更新数训练、独立几何验证、联合AP验证及三组汇总。
正式500步实验尚未启动。以下命令从仓库根目录执行，使用hgsfusion环境。

## 已检查的行为

- 43项CPU测试通过，覆盖旧几何/融合行为及新增老师、支持质量守恒、随机流隔离、空监督反向传播、验证文件与类别统计。
- S0/S1/S2均完成真实数据2次生成器更新；S1还使用2个数据worker，训练帧序列与其他组一致。
- 三组第0步候选/几何一致，首个更新的原监督loss一致；弱标签调度从0开始，后续才产生差异。
- S2完成5卡DDP、SyncBN、AMP的2次联合更新和4帧AP评估；各卡生成器梯度有限，AMP无跳步。
- 独立evaluate入口可加载新checkpoint，几何/AP/匹配统计可复现。4帧初始检测结果与此前完整验证保存的
  epoch19预测在数值容差内一致，最大score/box误差均小于1e-6。
- 48帧训练高斯老师与离线版本的接受位置一致，深度通过数值容差检查。

以上是实现检查，不能用2次更新和4帧验证判断方法是否涨点。

## 入口与改动范围

- `diffusion_online/lidar_teacher.py`：GPU/CPU局部查询、可达优先近邻、受约束高斯逆深度、原支持像素ID与质量限制。
- `pcdet/models/backbones_3d/vfe/online_radar_diffusion.py`：可选弱监督、独立随机流、分项日志及可选诊断。
- `tools/research/supervision_pilot.py`：prepare/train/evaluate三个子命令。
- `tools/research/audit_gaussian_teacher.py`：从固定48帧补诊断，独立于output下的旧脚本。
- `tools/research/summarize_supervision_pilot.py`：检查实验协议并在共同查询上比较。
- `tools/research/run_supervision_pilot.sh`：三组顺序执行及汇总。

这次没有修改reader/backbone/attention结构、前景筛选方式或点预算。原配置不启用新老师；
新老师没有可学习参数或额外state_dict键。推理不读LiDAR。弱监督warmup由专用小试入口设置，
不要只把WEAK_TEACHER加进旧YAML后直接运行tools/train.py。

S0=原2px；S1=原2px+可达优先6px；S2=原2px+受约束宽高斯逆深度。
新增标签只补原有效监督未覆盖处；前景仍为软约束，不可信标签不删除生成点/pillar。
高斯sigma=(3,6)，3sigma截断，至少3个支持像素、Neff>=2、支持跨度<=2m、std<=0.5m。
弱标签质量使用核质量、Neff和方差的固定启发式；S1使用像素距离质量。
两组都先保留原监督质量，再限制每个实测支持像素的直接+弱监督名义质量总和<=1。
这限制的是相关监督的重复质量，不代表像素间测量独立或质量已经概率校准。

原noise/depth权重各0.1；弱监督lambda在前100次成功更新从0升至0.25。
弱标签项除以有效弱标签查询数，保留绝对质量衰减。x0仍为相机Z残差除以2m。

## 环境与固定样本

```bash
cd /home/zhangyan/code/hgsfusion-research
conda activate hgsfusion
bash tools/research/run_supervision_pilot.sh prepare
```

默认输出根：`output/test/1018/gaussian_depth_pilot/experiments/`。
已经写好`manifest.json`：生成器512 train/128 val，联合1024 train/256 val；生成器子集包含于联合子集。
所有ID来自对应官方split并在info文件中存在，train/val不重叠。相同清单重复prepare只做一致性检查。
如需另一套实验目录，所有阶段统一设置`PILOT_OUTPUT=/path/to/new/root`，prepare后持续使用同一个值。

默认Python来自已激活环境；也可设置
`PILOT_PYTHON=/home/zhangyan/.conda/envs/hgsfusion/bin/python`。

## 阶段0：补充离线诊断

本次已运行，保存在：`output/test/1018/gaussian_depth_pilot/confirm48_diagnostics/`。
保留原confirm48/results.json。要自行重跑到实验根目录：

```bash
bash tools/research/run_supervision_pilot.sh audit
```

输出包括共同集合MAE/P95/>1m、全部受约束高斯大误差查询JSONL、支持像素ID/深度/权重、
原始质量查询NPZ、局部图像可视化、当前/历史来源和距离分组、支持复用质量统计。

补充结果：随机共同集合的>1m比例为高斯0.847%、近邻0.979%，差-0.132个百分点；
条带共同集合分别12.964%和13.639%，P95分别8.667m和8.764m，条带困难查询仍有长尾。
随机Cyclist的5个大误差约1.10/11.41/35.51/51.42/91.05m，近邻也出现相同背景深度问题；
这些查询在本次实际生成候选中均没有2px内对应点，不能直接认定它们已成为训练标签。
每帧约183.46个新增弱标签，引用约854.25个独立支持像素，质量/复用约束后有效质量约86.71。

## 阶段1：仅训练生成器，三组各500次更新

```bash
PILOT_GPUS=0 bash tools/research/run_supervision_pilot.sh generator
```

脚本顺序运行S0/S1/S2，并生成`generator_comparison.json/md`。
每组从同一个source_pillars epoch19开始，**仅加载权重，重新创建优化器**。
仅训练条件编码器和去噪器；单卡FP32，每批1帧，累积5批，500次成功更新。
固定Adam LR=1e-4、betas=(0.9,0.99)、weight_decay=0、clip10。
每来源4候选、最多256来源、train4步/eval8步及现有物理界限不变。

第0/100/300/500步保存checkpoint、独立val几何指标及关闭图像条件的对照。
关闭图像条件只影响条件编码，不改变候选射线选择，便于检查图像条件的作用。
参考LiDAR在生成完成后单独读取，不进入batch或条件特征。
主要看2px稀疏参考的同查询误差与尾部，6px参考为辅助；两者均来自独立val帧。
不因生成结果越界而把查询从几何统计中移除，另记inside与边界饱和率。

只跑某一组：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/research/supervision_pilot.py train \
  --stage generator --arm S2 \
  --manifest output/test/1018/gaussian_depth_pilot/experiments/manifest.json \
  --output output/test/1018/gaussian_depth_pilot/experiments/generator_S2
```

检查独立几何是否在多个检查点改善，以及Car/Ped/Cyclist和尾部是否退化。
若只降低自身老师loss，不进入联合实验；若S1更好，优先推进S1。
S1/S2具有各自的支持质量权重，因此本轮比较完整老师方案；不是单独核函数的等标签数消融。

## 阶段2：短程联合训练

阶段1通过后再执行；脚本不会自动衔接这个阶段。

```bash
PILOT_GPUS=0,1,2,3,4 bash tools/research/run_supervision_pilot.sh joint
```

三组仍重新从相同epoch19开始，不拿生成器阶段的不同终点作为初始化。
每组500次成功更新，固定Adam LR=1e-4、betas=(0.9,0.99)、weight_decay=0.01、clip10；
5卡每卡1帧，总batch5，SyncBN+AMP，持久GradScaler，初始scale=128。
第0/100/300/500步保存checkpoint并在固定256帧上做FP32检测/几何验证。
AMP非有限梯度会在所有rank共同跳过，并重试同一批数据和随机状态；不推进warmup或更新数。

只有4张卡时可运行：

```bash
PILOT_GPUS=0,1,2,3 bash tools/research/run_supervision_pilot.sh joint
```

该命令使用总batch4，三组都必须统一4卡；结果不能当作总batch5协议的复现。

输出包含两区域逐类AP、召回原始计数、类别标注数、预测文件及贪心3D-IoU匹配诊断。
未匹配预测计数没有官方评测的ignored-region处理，明确作为辅助诊断，不能替代官方FP/AP。
默认不使用`--skip_ap`；这个选项只供实现smoke检查。

## 汇总、单独验证与产物

```bash
python tools/research/summarize_supervision_pilot.py \
  --root output/test/1018/gaussian_depth_pilot/experiments --stage generator

python tools/research/summarize_supervision_pilot.py \
  --root output/test/1018/gaussian_depth_pilot/experiments --stage joint
```

汇总要求三组已完成，核对初始checkpoint、manifest、优化设置、代码hash和各rank成功更新的帧序列。
第0步几何必须一致；后续共同候选按frame/index对齐，并核对UV、来源、物理上下界。

重新验证某个生成器checkpoint：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/research/supervision_pilot.py evaluate \
  --stage generator --arm S2 \
  --manifest output/test/1018/gaussian_depth_pilot/experiments/manifest.json \
  --checkpoint output/test/1018/gaussian_depth_pilot/experiments/generator_S2/ckpt/step_0500.pth \
  --output output/test/1018/gaussian_depth_pilot/experiments/generator_S2_recheck
```

联合checkpoint改为`--stage joint`和对应路径即可；可用torch.distributed.run加速多卡验证。

每组目录包含metadata、resolved_config、manifest、关键代码快照、每rank训练JSONL、checkpoint、
每检查点验证JSON/NPZ；联合实验另存AP文本及result.pkl。NPZ保留候选标识，允许后续配对检查。
输出目录已有文件时训练入口会拒绝覆盖，不会自动恢复旧epoch/优化器。
当前入口支持权重初始化和独立验证，暂未提供中断后的优化器续训CLI；需续训时不能把init_ckpt当resume。

## 快速实现检查命令

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v

python tools/research/supervision_pilot.py prepare \
  --output output/test/1018/gaussian_depth_pilot/smoke_manifest \
  --generator_train 8 --generator_val 4 --joint_train 8 --joint_val 4

CUDA_VISIBLE_DEVICES=0 python tools/research/supervision_pilot.py train \
  --stage generator --arm S2 \
  --manifest output/test/1018/gaussian_depth_pilot/smoke_manifest/manifest.json \
  --output output/test/1018/gaussian_depth_pilot/smoke_new_run \
  --steps 2 --eval_steps 0,2 --workers 0
```

修改steps时相应修改eval_steps；正式实验保留默认500与0/100/300/500。
