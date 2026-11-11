# 空间证据残差 epoch 21：Car 退化与网络计算审查

日期：2026-11-09。本文以用户明确指定的 `spatial_evidence_full_20261102-162008` 的 epoch 21 为对象。工作区当前 HEAD 是较早的局部点集版本；本实验启用了动态图像采样和空间证据修正，因此结构解释采用实验自己的 source_snapshot，不把 HEAD 当成该实验源码。本次新增诊断脚本和报告，未修改生产模型、训练配置或权重，也没有启动训练。

## 1. 可复查的数据与口径

- 当前预测：`output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/eval/eval_with_train/epoch_21/val/result.pkl`。
- 官方对照：`output/cfgs/hgsfusion/hgsfusion_vod/official_vod_checkpoint/eval/epoch_no_number/val/default/result.pkl`。原日志记录从 `./hgsfusion_vod.pth` 加载936/936项，结果与用户表格近似一致；末位有舍入差异。
- GT：`data/vod_radar_5frames/kitti_infos_val.pkl`。两份预测均与1296帧ID和顺序逐一对齐。
- 主指标是本仓库 VoD 的3D AP11：Car IoU=0.5，Pedestrian/Cyclist IoU=0.25；AP40和BEV AP用于辅助诊断。
- 每帧、每区域、score=0.1/0.3/0.5的Car TP/FP/FN全部与 `compute_statistics_jit` 核对。
- 共同GT误差采用类别一致的一对一匹配，score≥0.1，宽松3D IoU>0.1；另以IoU>0.25做敏感性检查。匹配不保证实例身份绝对正确，且未覆盖全部漏检。
- 中心指几何中心，已将KITTI相机坐标中的底面中心Y减去height/2。X横向，Y垂直，Z前向；dimensions数组顺序为length/height/width。
- 源码快照清单56个文件的SHA256全部匹配。骨干pcnres18未进入该清单，但其工作区文件自初始提交以来未修改，checkpoint的conv4/neck权重形状也已核对。

[完整数值及逐目标诊断](../output/diag/spatial_evidence_car_audit_20261109/official_comparison.json)，[源码校验、参数量和真实采样调用数](../output/diag/spatial_evidence_car_audit_20261109/architecture_audit.json)。

[六面板诊断图 PNG](../output/diag/spatial_evidence_car_audit_20261109/car_diagnosis.png) / [可导出 PDF](../output/diag/spatial_evidence_car_audit_20261109/car_diagnosis.pdf)。图中PR横轴为评估器41个采样槽的标称recall网格；不是未经插值的逐预测阈值曲线。配对误差采用同一GT筛选；GT分量替换计数不可相加。

## 2. mAP提升来自其他类别，Car确有小幅退化

下表全部从保存预测复算，每行使用同一个权重。

| 模型 | EAA Car | Ped | Cyc | mAP | 走廊Car | Ped | Cyc | mAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方权重 | 51.675 | 52.637 | 72.584 | 58.965 | 88.272 | 62.616 | 87.490 | 79.460 |
| 指定实验 epoch21 | 51.418 | 54.619 | 74.825 | 60.288 | 87.006 | 64.241 | 88.217 | 79.821 |
| 当前−官方 | −0.256 | +1.983 | +2.241 | +1.323 | −1.266 | +1.624 | +0.726 | +0.361 |

| Car补充指标 | 官方 | 当前 | 差值/百分点 |
|---|---:|---:|---:|
| EAA 3D AP40 | 51.487 | 49.955 | −1.533 |
| 走廊3D AP40 | 88.809 | 87.509 | −1.300 |
| EAA BEV AP11 | 59.322 | 55.943 | −3.380 |
| 走廊BEV AP11 | 88.692 | 87.034 | −1.658 |

Car下降并非全部由AP11采样造成，BEV也下降，问题涉及平面框的中心、长度、朝向和候选/排序。BEV和3D的AP差不能直接拆成垂直误差贡献，因为配对和排序也会变化。

## 3. 哪些框分量退化

2810个双方均宽松匹配的相同Car GT：

| 指标，越低越好 | 官方 | 当前 | 判断 |
|---|---:|---:|---|
| 横向X MAE/m | 0.1765 | 0.1661 | 改善 |
| 垂直Y MAE/m | 0.1019 | 0.1078 | 小幅变差 |
| 前向Z MAE/m | 0.2529 | 0.2672 | 小幅变差 |
| 3D中心距离均值/m | 0.3706 | 0.3784 | 小幅变差 |
| 长度MAE/m | 0.3492 | 0.4096 | 明确变差 |
| 宽度MAE/m | 0.0820 | 0.0774 | 改善 |
| 高度MAE/m | 0.0928 | 0.0873 | 改善 |
| 体积相对绝对误差 | 14.42% | 15.68% | 变差，主要尺寸问题指向长度 |
| 车身轴向yaw MAE/度，模π | 6.096 | 7.509 | 明确变差 |
| 完整朝向yaw MAE/度，模2π | 32.626 | 35.774 | 变差 |
| 完整朝向误差>90°比例 | 16.44% | 17.86% | 变差 |
| 平均3D IoU，越高越好 | 0.6385 | 0.6252 | 下降 |

长度有明显偏长趋势：平均有符号误差+0.0964m→+0.1931m；走廊内+0.1285m→+0.2852m。不能概括为长宽高全部退化。180°车头反转会影响完整朝向统计，但不改变长方体IoU；解释3D AP应优先看模π轴向误差。

**走廊内899个相同GT：** 中心距离0.2676→0.2459m改善，X/Y/Z MAE均改善；但长度0.3700→0.4383m、轴向yaw 4.431°→5.790°变差，IoU 0.7153→0.7046。因此走廊Car下降不能简单归结为“中心不准”。走廊完整yaw均值14.506°→13.524°改善，同时轴向变差：两种朝向定义需要区分。

**≥30m的1240个相同GT：** Z MAE 0.2895→0.3284m，中心0.4303→0.4607m，长度0.2899→0.3798m，轴向yaw 6.323°→8.089°；远处的长度、朝向和定位均有退化。

**匹配敏感性：** 将共同匹配门槛提高至IoU>0.25，剩2645个GT，长度0.3401→0.4085m、轴向5.364°→6.578°、Y 0.0930→0.0985m仍变差；X和宽高仍改善。方向性结论没有依赖最宽松匹配。

## 4. 漏检与排序比全体均值更重要

固定score≥0.1、3D IoU>0.5：

| EAA Car | 官方 | 当前 | 差值 |
|---|---:|---:|---:|
| 有效GT | 4291 | 4291 | 0 |
| TP | 2406 | 2312 | −94 |
| FP | 5024 | 5246 | +222 |
| FN | 1885 | 1979 | +94 |
| FN中存在同类IoU 0.1–0.5候选 | 765 | 701 | −64 |
| FN中没有同类IoU>0.1候选 | 1120 | 1278 | +158 |

后两项仅指score≥0.1、NMS后的保存预测。“没有候选”可能来自低分、NMS、严重错位或内部未产生，不能直接说生成器没有生成点。

| GT相机Z距离 | GT | 官方TP | 当前TP | 变化 |
|---|---:|---:|---:|---:|
| <15m | 744 | 500 | 498 | −2 |
| 15–30m | 1538 | 881 | 884 | +3 |
| ≥30m | 2009 | 1025 | 930 | −95 |

净少检94个，远处少95个；远处recall约51.02%→46.29%。这是EAA Car最明确的召回短板，不是所有距离均下降。

走廊采用独立ROI评估，不能直接将EAA匹配结果按GT位置筛选后当作ROI计数：

| 走廊score门槛 | 官方TP / FP | 当前TP / FP |
|---|---:|---:|
| 0.1 | 852 / 365 | 842 / 609 |
| 0.3 | 811 / 34 | 791 / 101 |
| 0.5 | 729 / 6 | 681 / 25 |

走廊同时存在误检增加和高分召回减少。共同匹配车辆平均score反而0.723→0.777，不支持“所有车分数都下降”的说法；平均score也不能证明排序更好。ROI有效GT为955，忽略预测可吸收GT，所以部分行TP+FN小于955，JSON显式保留了这部分计数。

### 官方检出、当前丢失：固定框分量替换

EAA同一GT对齐后，官方TP而当前FN共289个，当前新增TP为195个。289个丢失GT中，191个仍有当前IoU>0.1宽松配对，可做固定配对诊断；其余98个不能由这份保存结果做可靠分量分解。

| 将当前框一个分量替换为GT | 恢复IoU>0.5的框数 /191 |
|---|---:|
| 完整XYZ中心 | 154 |
| 仅X | 86 |
| 仅Y | 68 |
| 仅Z | 50 |
| 仅yaw | 36 |
| 完整长宽高 | 26 |
| 仅长度 | 25 |
| 仅高度 / 仅宽度 | 3 / 3 |

这是理想分量修正的诊断，不是AP收益；各项不独立、不能相加，也不能用于“中心导致80.6%的AP下降”这样的表述。修正全部尺寸不一定比单修长度恢复更多：分量误差可能互相补偿。

191个丢失样本的中心误差尾部明显：X MAE 0.1834→0.3839m，Y 0.1099→0.1917m，Z 0.2276→0.6075m，轴向yaw 8.392°→17.324°。128个属于≥30m。结论应区分：**整体分量统计优先关注长度和轴向；真正丢失的可配对车辆优先关注中心偏移尾部；另有大量远处候选不可用。**

## 5. 指定实验的具体网络结构

空间范围[0,51.2]×[−25.6,25.6]×[−3,2]m，网格320×320×31，Pillar边长0.16m。下图省略batch维；主干使用ResNet101，Swin-L用于离线Mask2Former语义缓存。

```mermaid
flowchart TD
    I[RGB] --> F[冻结ResNet101四层特征<br/>256/512/1024/2048 → 每层64]
    R[五帧真实雷达+前景语义副本] --> C[最多256来源<br/>每来源8提案软选4个]
    C --> D[同来源XYZ点集扩散<br/>87→64 query, 4头组内attention]
    F --> K[四尺度×3×3=36个图像token<br/>低噪声时按预测clean XYZ刷新K/V]
    K --> D
    D --> G[最多1024生成点<br/>3m位移、±2m来源距离/FOV约束]
    R --> P[共享31→32 MLP+LN<br/>测量max / 生成加权max + 残差gate]
    G --> P
    P --> B[稀疏32@320²→64@160²→128@80²<br/>FPN→128@320²]
    F --> V[F2V: 四尺度投影<br/>256→128通道, 31高度]
    V --> H[高度压缩3968→128<br/>图像BEV 128@320²]
    P --> E[5通道格内证据]
    B --> S[DSM/ASPP原空间logit]
    B --> A[空间残差<br/>Radar128→16, Image128→16<br/>concat37→16→1]
    H --> A
    E --> A
    S --> W[sigmoid logit+delta]
    A --> W
    H --> M[图像BEV乘空间权重]
    W --> M
    M --> SE[concat Radar/Image:256<br/>3×3 Conv+BN+ReLU+SE]
    B --> SE
    SE --> O[AnchorHeadSingle<br/>分类18/回归42/方向12通道<br/>score0.1 + NMS0.01]
    L[仅训练LiDAR局部点集] -.noise/set/quality标签.-> D
```

### 前端扩散与动态采样

- 雷达23维描述中的图像分数/质量槽置零，与16维零向量经39→64→64 MLP，再拼接一个学习的proxy标量，得到65维条件。
- query输入65维条件+3维带噪状态+3维初始相对位移+16维时间编码，即87→64。同来源最多4点用4头self-attention，FFN64→128→64；图像cross-attention读取36个64维token。
- 输出为雷达head64→64→3，加上带可学习gain和图像质量调制的图像head64→64→3；预测三维噪声ε。
- 100步线性beta=0.0001…0.1日程；x0=(LiDAR匹配目标−prior)/2m。局部教师在候选中心1.5m内找种子，取其0.6m邻域，最多32点、至少4点，0.1m去重；FPS+4!固定匹配。教师选择不读取预测坐标或GT对象框。
- 动态采样阈值t/99≤0.35：先按初始K/V预测clean XYZ，detach坐标后重新投影采样，再在同一带噪状态和同一时间步预测ε。
- **4步训练采样=[99,66,33,0]，实际6次去噪、2次刷新；8步验证=[99,85,71,57,42,28,14,0]，实际11次去噪、3次刷新。** 这里假定有有效图像条件；整帧图像dropout可取消刷新。已用快照的原sample函数和计数替身核对。
- 图像CNN特征图每帧只提取一次，K/V会刷新。不能沿用旧版本“全程固定K/V”的描述。LiDAR仅训练期提供教师，不参与推理。

### Reader、空间残差和检测头

共享编码器为Linear31→32（无bias）+LayerNorm+ReLU。实测路包含raw与前景语义副本；生成路先经独立29→32→1质量头，使用：

```text
w_j = stop_gradient(sigmoid(q_logit_j)) * geometry_j / K_source(j)
f_m = max_i shared_MLP(measured_i)
f_g = max_j [w_j * shared_MLP(generated_j)]
F_pillar = f_m + sigmoid(MLP_68→32→32(...)) * Linear_32→32(f_g)
```

“共享”指同一个MLP的参数；实测和生成分别pool。原始点和语义副本不是数值完全相同的网络输入，不能直接去重。生成点新增的Pillar坐标会进入共同稀疏骨干，即使gate很小也不会自动删除该稀疏位置。

实际供neck的三尺度为32@320²、64@160²、128@80²。conv34先拼64+128=192通道压到128，上采样；conv23拼32+128=160通道压到128，最终128@320²。代码中的注释仍有旧尺度，不能照抄为当前输出。

空间证据E为：log1p(raw数量)、log1p(生成数量)、log1p(不同生成来源数)、预测几何质量均值、质量存在标记。raw计数排除前景语义副本；E和q均detach，不包含GT/LiDAR标签。空间修正只有9489参数：

```python
delta = Conv1x1_16to1(SiLU(Conv3x3_37to16(
    cat(Conv1x1_128to16(radar_bev),
        Conv1x1_128to16(image_bev), evidence_5ch))))
spatial_weight = sigmoid(original_radar_logit + delta)
image_bev = image_bev * spatial_weight
fused = SE(ReLU(BN(Conv3x3_256to256(cat(image_bev, radar_bev)))))
```

delta最后一层零初始化，后续没有显式幅度上限；一个空间通道同时调制三类图像特征。它是原logit上的残差，不是后来实验的雷达/图像概率soft-union。

每格6个anchor（三类×两个角度），总614400个anchor。头的实际权重形状验证为分类[18,256,1,1]、回归[42,256,1,1]、方向[12,256,1,1]。Car anchor尺寸3.9×1.6×1.56m，正负匹配阈值0.6/0.45；两方向bin。最终class-agnostic NMS，阈值0.01；它可能影响邻近物体竞争，但后NMS保存结果不能证明某个候选由NMS删除。

总loss为：

```text
L = L_cls + 2*L_loc + 0.2*L_dir
    + L_DSM_focal
    + 0.1*L_noise + 0.1*0.5*(L_set_precision + L_set_coverage)
    + 0.1*L_reader_quality_BCE
```

Reader质量标签exp(−0.5*(到教师集合的最近距离/0.5m)^2)，缺失标签忽略。没有额外delta专用loss，空间残差受检测和DSM监督；配置保留的图像DDNLoss不执行，因为USE_DEPTH=False。样本/来源权重和各项归一化在实现内，不能仅从标量系数估计梯度贡献。

### 对应真实代码

以下链接指向本实验的冻结源码，避免工作区旧版本混淆：

| 功能 | 实现 |
|---|---|
| 总前向，FFN→扩散→F2V→Radar→DSM | [fusion_vfe.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/pcdet/models/backbones_3d/vfe/fusion_vfe.py) |
| 候选、XYZ采样、移动后语义/Doppler、教师/loss | [online_radar_diffusion.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/pcdet/models/backbones_3d/vfe/online_radar_diffusion.py) |
| 去噪网络、动态预测校正、DDIM、11轮约束 | [point_set_diffusion.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/diffusion_online/point_set_diffusion.py) |
| clean XYZ投影与K/V刷新 | [state_image_sampling.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/diffusion_online/state_image_sampling.py) |
| 36个图像token编码 | [image_cross_attention.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/diffusion_online/image_cross_attention.py) |
| 局部LiDAR教师、匹配与双向集合loss | [point_set_teacher.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/diffusion_online/point_set_teacher.py) |
| 共享MLP、质量头、pool、残差gate | [source_aware_pillar_encoder.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py) |
| F2V | [frustum_to_voxel_multi_scale.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/pcdet/models/backbones_3d/vfe/image_vfe_modules/f2v/frustum_to_voxel_multi_scale.py) |
| 五维证据与37→16→1空间残差 | [spatial_evidence.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/pcdet/models/backbones_3d/vfe/spatial_evidence.py) |
| 高度压缩、ASPP、sigmoid(logit+delta)、DSM loss | [radar_occupancy_2d_v2.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/pcdet/models/backbones_3d/vfe/radar_occupancy_2d_v2.py) |
| 256通道BEV融合与SE | [fusion_after_bev_se_direct.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/pcdet/models/fusion/fusion_after_bev_se_direct.py) |
| 总loss接线 | [caddn.py](../output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/source_snapshot/pcdet/models/detectors/caddn.py) |
| 未修改的骨干 / neck / 检测头 | [pcnres18.py](../pcdet/models/backbones_3d/vfe/pillarnet_modules/pcnres18.py)、[lss_fpn.py](../pcdet/models/backbones_3d/vfe/pillarnet_modules/lss_fpn.py)、[anchor_head_single.py](../pcdet/models/dense_heads/anchor_head_single.py) |

## 6. 冗余计算与成本

### 已确认可优先处理的无效工作

1. **conv4每次前向都执行但输出未用。** OUT_INDICES=[0,1,2]，forward仍计算conv4(x_conv3)，neck只消费前三层。该阶段2,657,792参数。原forward的轻量调用追踪确认调用1/2/3/4而返回1/2/3；这是继承的骨干问题，不能当作此次空间残差独有缺陷。可按最大所需stage停止前向，先保留模块/权重名兼容checkpoint。它不参与检测输出路径，训练时仍会更新其自身BN统计；不要承诺跳过后整个state_dict逐项一致。
2. **XYZ可行性回退固定跑11轮。** 已接受点仍反复投影、增强、求范数；当所有点首轮通过时，后10轮不改变结果。可复用常量/来源范数，并研究仅处理未接受点或全通过早停。CUDA上的条件同步也有成本，速度收益需实测。
3. **随机t监督中的全量第二次去噪/图像重采样。** 低t组需要刷新，但混合批次的高t组也执行corrected，最后被where丢弃。每来源四点共享t且组间attention隔离，可以按完整有效来源组裁剪第二遍，而非逐点拆开。需要验证损失、梯度、分组索引和DDP等价；推理的共同低t步中第二遍本身是动态采样设计，不应整个删除。
4. **重复栅格化。** Reader已计算Pillar坐标、点到格索引和生成计数；build_evidence再次过滤/floor/聚合。可在网格一致时复用索引和计数。不同source数、排除前景副本的raw数仍需按其定义补算，不能直接拿Reader的所有实测计数替换。
5. **训练/验证的诊断同步开销。** 多处float(tensor)、int(tensor.sum())、bool(active.any())及逐帧日志产生潜在GPU同步；空间修正还每帧额外算一次原logit.sigmoid()，仅用于记录概率差。建议将非必要诊断按周期采样、合并一次传CPU；关键控制条件需要保留或重新组织。

### 未执行的参数残留，与前向冗余分开

- 旧BaseDepthModel.image_encoder保留2080参数，但IMAGE_CROSS_ATTENTION路径不执行。
- DeepLab classifier保留16,146,257参数，但USE_DEPTH=False且多尺度路径不执行classifier。它影响checkpoint/模型驻留，不可算作每帧执行16M参数的卷积。Adam状态通常按梯度懒创建，不能直接声称这些参数都有完整优化器状态。
- 旧射线/S1/surface分支及配置保留用于兼容，局部点集分支提前返回，不会把这些loss再算一遍。
- xyz分支仍计算并导出ray_direction等当前后端不消费的元数据；可做按需诊断输出，收益预期较小。
- 同一个RadarOccupancy实例有两个注册名，不代表前向执行两次；FFN也只执行一次。前景语义副本与raw的输入字段不同，不应当作普通重复点直接删除。

### 昂贵但不属于重复工作的部分

F2V在320×320×31个体素上做等价256→128线性投影，理论约104.0G MAC/帧；高度压缩3968→128约52.0G MAC/帧。128×31×320×320特征体本身约0.757GiB FP16或1.514GiB FP32，不包含梯度和临时张量。

这说明主成本不一定来自仅9489参数的空间残差。F2V分尺度投影和高度分块压缩是内存策略；checkpoint在反向重算是显式计算换显存，不能当作无意重复。卷积/BN/ReLU存在时，直接删掉高度维或将所有投影提前到二维通常不等价。

当前环境无可用CUDA，本次没有GPU profiler，不能给出这些优化的实际FPS、显存峰值或加速比。原eval_utils计时还存在infer_time模式覆盖start_time的问题，日志sec_per_example不能直接拿来比较FPS。

## 7. 下一步的优先顺序与边界

1. **先捕获远处Car的pre-NMS分数/框。** 针对净少95个远处TP以及新增无候选FN，区分分类分数、NMS和严重错位；同时按真实雷达支持数、选中来源数、生成覆盖统计。保存预测已足够证明输出问题，尚不足以定位内部原因。
2. **分别检查长度偏长与yaw。** 对训练/验证按距离和GT长度统计有符号误差、heading bin错误，以及anchor正样本分布。当前长度偏差和轴向退化在IoU>0.25敏感性检查中仍存在，值得优先；不能据此直接断言应换anchor或增大dir loss。
3. **单独看中心误差尾部。** 在191个可配对丢失框上，中心修正比yaw或尺寸能恢复更多；不能用走廊平均中心改善否定这些失败。按X/Y/Z、观测时间、是否纯生成Pillar分层。
4. **固定epoch21做空间残差幅度消融。** sigmoid(logit+γ*delta)，γ=0/.25/.5/1，观察Car AP40、走廊FP和远距recall，并统计delta在三类GT及背景的有符号分布。γ=0仍是共同训练后的模型，不等于官方或上一轮模型。
5. **工程优化先做conv4和日志，再做动态采样的局部分组计算。** 这些与精度改动分开验证。不能将减少8步到4步当成等价去冗余；动态采样次数和轨迹都会变化。
6. 上一份局部教师审计针对较早固定K/V权重，不能把其中的远处教师覆盖比例或像素漂移数原样套给本实验。教师算法相同也不等于所有生成几何、选模与输出统计相同。

所有因果结论仍需固定权重干预或同条件重训。官方与该实验同时在前端、Reader、动态图像采样及空间残差上存在差异，不能把全部Car差距归因于新增空间证据模块。

## 8. 复现

```bash
PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 \
/home/zhangyan/.conda/envs/hgsfusion/bin/python tools/research/audit_car_saved_predictions.py \
  --current output/cfgs/hgsfusion/hgsfusion_vod_spatial_evidence/spatial_evidence_full_20261102-162008/eval/eval_with_train/epoch_21/val/result.pkl \
  --reference output/cfgs/hgsfusion/hgsfusion_vod/official_vod_checkpoint/eval/epoch_no_number/val/default/result.pkl \
  --output output/diag/spatial_evidence_car_audit_20261109/official_comparison.json \
  --plot_output output/diag/spatial_evidence_car_audit_20261109/car_diagnosis
```

[诊断脚本](../tools/research/audit_car_saved_predictions.py)仅读取本地可信pickle，不运行模型。结果包括AP11/AP40、BEV AP、两个区域固定阈值计数、匹配敏感性、各分量均值/MAE/P90、191个失败框及分量替换结果。本次完整验证通过，与双方日志逐类指标对齐。独立训练重复与GPU消融未执行。

