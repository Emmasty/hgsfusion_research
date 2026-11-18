# research/lite_compute_dsm_improve：代码与张量维度说明

核对基准：提交 f8ea91eb6e96d0adc3abf6b1870ffe3c88937405。
配置：[hgsfusion_vod_consistency_dsm.yaml](../tools/cfgs/hgsfusion/hgsfusion_vod_consistency_dsm.yaml)。
对应实验：state_consistency_dsm_full_20261110-185206，第21轮最佳全区域/走廊 mAP 为60.256962/82.323160。

本说明以 Git 中的该提交为准，没有包含 feature_enhance_fusion 的在线点语义头或额外 source-aware DSM。
该实验 manifest 中能够与本次提取文件对应的51个源码/配置 SHA256 全部匹配。

## 1. 维度约定与实际执行顺序

- B：单进程 batch；原四卡训练每卡 B=1，总 batch=4。
- H,W：图像高、宽。读取本地 train 5139 帧和 val 1296 帧 info，全部为1216×1936。
- N：一个 batch 内打包的点数；R/F/V 分别表示原始雷达、RHGM实测前景副本、在线生成点数。
- A≤256：单帧扩散源锚点数；Q≤4A≤1024：筛选后的候选数；G≤A：仍有候选的源组数。
- M：batch 内有效 Pillar 数；不是固定点数×固定点数的稠密体素输入。
- 点云范围：[0,51.2)×[-25.6,25.6)×[-3,2)m。
- 配置体素大小0.16m；round((max-min)/voxel_size)=[320,320,31]。
- 特征体约定 B,C,Z,Y,X；BEV约定 B,C,Y,X。

实际顶层 module_list 为 CaDDN → FusionVFE → FusionAfterBEVSEDirect → AnchorHeadSingle。
没有额外 BACKBONE_2D、ROI head、PointHead；雷达骨干与 Neck 已封装在 FusionVFE.RadarVFE 内。

FusionVFE.forward 的真实顺序：

    ImageVFE.ffn
      → OnlineRadarDiffusion
      → ImageVFE.f2v
      → RadarVFE / PillarNet
      → RadarOccupancy2DV2（含图像高度压缩与 ConsistencyDSM）

随后执行融合和检测。图像编码一次，二维特征被扩散和 F2V 复用。

代码：[Detector3DTemplate.build_networks](../pcdet/models/detectors/detector3d_template.py:36)、
[FusionVFE.forward](../pcdet/models/backbones_3d/vfe/fusion_vfe.py:135)、
[CaDDN.forward](../pcdet/models/detectors/caddn.py:40)。

## 2. 数据输入与两个离线语义接口

代码：[get_online_input_points](../pcdet/datasets/kitti/vod_dataset.py:125)、
[collate_batch](../pcdet/datasets/dataset.py:218)、
[get_diffusion_mask_maps](../pcdet/datasets/kitti/vod_dataset.py:226)。

| 数据 | 单帧或 batch 形状 | 内容 |
|---|---|---|
| 原始雷达 | R×7 | XYZ3、RCS、v_r、v_r_comp、time；来自五帧雷达文件 |
| RHGM real_points缓存 | F×15 | XYZ3＋物理属性4＋八类 one-hot |
| 输入点 | (R+F)×17 | 物理7＋语义槽8＋类型标志2 |
| 打包点 | N×18 | 在最前面添加 batch index |
| RGB | B×3×1216×1936 | 先按[0,1]加载，再做预训练归一化 |
| 标定 | B×4×4、B×3×4 | trans_lidar_to_cam、trans_cam_to_img |
| 三维增强矩阵 | B×4×4 | lidar_aug_matrix |
| soft_score/class_id | B×1216×1936 | uint8实例分数0–255、类别0–8 |
| GT框 | B×N_gt_max×8 | XYZ、长宽高、yaw、类别1/2/3 |
| 训练LiDAR | N_lidar_batch×4 | batch index＋相机坐标XYZ；推理不读取 |

类型标志的实际值：原始点(1,1)、前景副本(0,0)、生成点(0,1)。不能只按第二个标志判断生成点。
原始点的八个语义槽最初为1占位，但共享Reader不将它们作为原始点的语义预测。

这里的 USE_VIRTUAL_POINTS=true 允许读取RHGM缓存；在线模式只取其中 real_points 前景副本，
不使用缓存 virtual_points，所有新增几何点来自在线扩散。

两个离线语义接口不同：

1. RHGM .pkl.npy 的前景副本携带硬类别；当前缓存布局没有实例置信度列。
2. prepare_masks.py 的 .npz 同时保留类别和实例分数。重叠区域优先较高的量化分数。
   soft_score是实例分数投到二值mask后的图，不是校准过的逐像素概率。

外部分割源为Cityscapes八类实例Mask2Former Swin-L；它不在检测器前向图中，不接收检测梯度。
离线模型见 segmentation_model/mask2former_swinL；检测器的图像骨干仍为ResNet101。

## 3. 图像编码器：四尺度不等于四级逐次下采样

代码：[DDNTemplate](../pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/ddn/ddn_template.py:16)、
[DepthFFN.forward](../pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/depth_ffn.py:110)、
[BasicBlock2D](../pcdet/models/model_utils/basic_block_2d.py:4)。

构造 torchvision DeepLabV3-ResNet101，复用 backbone 的 layer1–layer4。
由于 DeepLabV3 使用空洞卷积，layer3、layer4不继续将空间减半。
以下形状已用本地 torchvision 无权重下载的 meta 前向核对：

| 层 | 输入/输出形状 |
|---|---|
| RGB | B×3×1216×1936 |
| conv1，7×7/stride2 | B×64×608×968 |
| maxpool，3×3/stride2 | B×64×304×484 |
| layer1，3个bottleneck | B×256×304×484 |
| layer2，4个bottleneck | B×512×152×242 |
| layer3，23个bottleneck | B×1024×152×242 |
| layer4，3个bottleneck | B×2048×152×242 |
| 四个独立channel_reduce | 1×1 Conv＋BN＋ReLU，各自输出64通道 |
| batch_dict.features | [B×64×304×484，B×64×152×242，B×64×152×242，B×64×152×242] |

freeze_backbone=true 设置骨干参数 requires_grad=false；代码没有因此自动把骨干BN固定为eval，
运行统计仍取决于父模型 train/eval 状态。四个channel_reduce可训练。

USE_DEPTH=false：81通道深度classifier虽参与构造，但不执行前向；不计算图像深度loss，
也不输出Car等语义分割。原Swin-L语义仍由离线缓存提供。

## 4. 在线扩散：锚点、23维条件与图像token

代码：[OnlineRadarDiffusion._one_frame](../pcdet/models/backbones_3d/vfe/online_radar_diffusion.py:573)、
[_radar_condition](../pcdet/models/backbones_3d/vfe/online_radar_diffusion.py:408)、
[BaseDepthModel](../diffusion_test/radar_prior_model.py:16)、
[select_image_supported_rays](../diffusion_online/geometry.py:118)。

只从原始雷达标志大于0.5的点选源，不从RHGM前景副本选源。
训练超过256点时随机选256；推理超过256时按输入序号等间隔选256。
先撤销三维增强，在原雷达坐标中构造提议和计算几何。

每源8个提议（4×proposal_factor2），球坐标高斯扰动标准差0.4m/1°/0.5°。
使用雷达候选顺序、离线mask分数、同类支持与图像亮度质量软排序，保留4个。
第一个槽固定保留，不受图像排序影响。过滤视野后Q可能小于4A。

| 23维条件原始布局 | 维数 |
|---|---:|
| 源XYZ＋源属性RCS/v_r/v_r_comp/time | 7 |
| 最近至多8个雷达邻居相对坐标均值 | 3 |
| 邻居相对坐标标准差 | 3 |
| 候选相对源XYZ位移 | 3 |
| 源点相机深度 | 1 |
| 候选归一化UV | 2 |
| 候选与源点UV差 | 2 |
| mask分数 | 1 |
| 图像亮度质量 | 1 |

实际 IMAGE_CROSS_ATTENTION 路径中，最后两维先清零，再拼16个零占位，得到Q×39。
条件网络 Linear39→64→64，两次SiLU；旧RGB patch encoder冻结且不执行。
depth_head为Linear64→1，以5*tanh输出参考标量；归一化后拼回，最终条件Q×65。
参考深度直接监督关闭；该标量只作为条件继续学习，不是点集x0教师。

图像上下文见 [prepare_image_context](../diffusion_online/image_cross_attention.py:58)：

- 每个候选在每尺度采3×3窗口，4×9=36个token。
- 每个64通道采样值经Linear64→64，加二维相对位置编码和尺度嵌入，再LayerNorm。
- Key、Value分别为Q×36×64；valid为Q×36；图像质量Q。
- 4头，每头16维；训练按帧以0.15概率丢弃图像上下文，保留雷达路径。
- UV匹配三维逆增强、图像水平翻转、有效尺寸与batch padding。

## 5. 联合XYZ去噪与状态感知重采样

代码：[LocalImagePointSetDenoiser](../diffusion_online/point_set_diffusion.py:51)、
[predict_point_set_noise](../diffusion_online/point_set_diffusion.py:94)、
[sample_point_set](../diffusion_online/point_set_diffusion.py:121)、
[StateImageSampler](../diffusion_online/state_image_sampling.py:16)。

扩散变量是候选先验q到目标点y的XYZ残差，以2m归一化：z0=(y-q)/2。
训练加噪zt=sqrt(alpha_bar[t])*z0+sqrt(1-alpha_bar[t])*epsilon。
同一源组共用随机时间步；噪声表T=100，beta从1e-4线性增至0.1。

| 去噪结构 | 形状 |
|---|---|
| 雷达条件＋当前XYZ噪声＋候选相对源位移＋时间sin/cos | Q×(65+3+3+16)=Q×87 |
| Query投影 Linear＋SiLU＋LayerNorm | Q×87→Q×64 |
| 同源分组 | G×4×64；缺失候选用valid屏蔽 |
| 4头组内自注意力＋残差LN | G×4×64 |
| FFN64→128→64＋残差LN | G×4×64 |
| 解包 | Q×64 |
| 对图像36个K/V交叉注意力 | Q：Q×4×1×16；K/V：Q×4×36×16 |
| 雷达noise head | 64→64→3 |
| 图像noise head | 64→64→3 |
| 最终噪声 | Q×3，雷达输出＋可学习gain×图像可用性×图像输出 |

训练生成路径执行4个DDIM时间步，推理8个；不表示每步增加一批点。
采样从Q×3标准高斯出发，每步预测epsilon、重构干净位移，并按欧氏范数限制位移不超过3m。
最终位置为q+2*z0_hat。

归一化时间≤0.35时，先预估干净位置，将其投影到图像更新K/V，
然后在同一个zt、同一个t重新预测epsilon。第一遍的位置选择detach，
第二遍重采样图像特征与Q/K/V仍可学习。它没有增加一个DDIM时间步。
4步时间表[99,66,33,0]中有2步可能刷新；8步表中有3步可能刷新，
因此图像有效时去噪器调用次数可达6/11，不能把4/8当作总网络调用次数。

生成后执行视野、点云范围、源雷达距离差≤2m约束；不满足时按1、1/2、…回退位移，
仍无效则剔除。RAY_CONSTRAINTS=false表示XYZ可联合移动，不是固定射线深度扩散。

生成点V×17，batch打包后V×18；为最终位置重新查询离线类别/分数。
source_context模式下生成点RCS位置不作为真实测量使用；保留源属性于metadata，
估计投影Doppler及其可信度，供Reader读取。

## 6. 训练专用LiDAR点集教师

代码：[local_lidar_point_sets](../diffusion_online/point_set_teacher.py:15)、
[point_set_geometry_loss](../diffusion_online/point_set_teacher.py:95)、
[_point_set_frame](../pcdet/models/backbones_3d/vfe/online_radar_diffusion.py:434)。

LiDAR原始相机XYZ转到原雷达坐标，并按增强后的最终检测范围过滤。
教师关联由候选先验决定，不由预测生成点或GT框决定；mask筛选改变先验时可间接改变关联。

- LiDAR按0.1m体素去重。
- 以同源候选中心寻找距离≤1.5m的测量seed，取seed周围0.6m局部点集。
- 最多32个支持点，至少4个，并满足源雷达距离约束。
- FPS选目标点；每组最多4个候选，用枚举排列确定固定匹配。
- support为G×32×3，support_valid为G×32，target为G×4×3，权重G。
- 标签与匹配不反传；同一测量被多个源复用时有支持质量归一化/上限。

L_diffusion=0.1*L_noise+0.1*L_set。
L_noise是按组/教师权重归一化的噪声MSE。
L_set为生成→测量、测量→生成两向最近距离SmoothL1的均值，beta=0.5m。
Reader同时获得每个生成点的最近集合误差与监督权重，二者不作为点特征。

## 7. Reader：31维统一输入、质量加权与Pillar残差

代码：[_shared_measured_input](../pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py:230)、
[_frame_features](../pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py:255)、
[encode_pillars](../pcdet/models/backbones_3d/vfe/pillarnet_modules/source_aware_pillar_encoder.py:304)。

原始点与RHGM副本合为实测分支，生成点为生成分支；共享一个点MLP。
生成分支先构造29维特征，再拼两维类型标志成为31维；实测分支直接映射到同样布局：

| 31维槽位，左闭右开 | 内容 |
|---|---|
| 0:3 | 归一化XYZ，尺度[50,25,3] |
| 3:6 | 相对Pillar中心XYZ偏移 |
| 6:9 | 相对源锚点位移，实测点填0 |
| 9 | 相机深度位移，实测点填0 |
| 10 | 候选先验相机深度，实测点填0 |
| 11 | 几何先验分数；实测点为1 |
| 12:16 | 源RCS/速度/time，上下文尺度[20,10,10,4] |
| 16:18 | Doppler对；生成点乘投影Doppler可信度 |
| 18 | Doppler可信度；实测点为1 |
| 19:27 | 八维语义；原始点为0，前景副本one-hot，生成点one-hot×mask分数 |
| 27 | 生成点mask分数；前景副本为1、原始点为0 |
| 28 | 生成点图像亮度质量；实测分支为0 |
| 29:31 | 两维类型标志 |

共享编码器为Linear31→32（无bias）＋LayerNorm32＋ReLU，输出N×32。
没有新增的三来源语义头，也没有当前在线语义方案的四维概率残差。

独立质量头：生成输入detach后，Linear29→32＋ReLU＋Linear32→1。
训练标签q*=exp(-0.5*(最近集合误差/0.5m)^2)，使用0.1倍加权BCE。
没有教师支持的点忽略；推理只使用预测质量，不读取教师。

生成池化权重为：detach(sigmoid(质量logit))×几何先验×同源点数倒数。
实测分支逐Pillar max；生成分支对加权点特征做weighted max。
若同源点分布在不同Pillar，同源归一化仍按该源有效点总数计算。

每Pillar得到实测32维、生成32维；拼接两种存在标志、log(1+实测数量)、生成权重质量和，
得到M×68。门控Linear68→32→32，ReLU后Sigmoid，初始化0.1。
生成投影Linear32→32，最终：F_pillar=F_measured+gate*W(F_generated)。
仅含生成点的新Pillar也被保留。输出稀疏features M×32、indices M×3=[batch,y,x]，
spatial_shape=[320,320]。

## 8. 雷达稀疏骨干与Neck

代码：[PillarNet](../pcdet/models/backbones_3d/vfe/pillarnet.py:12)、
[SpMiddlePillarEncoder18](../pcdet/models/backbones_3d/vfe/pillarnet_modules/pcnres18.py:200)、
[FPN_LSS](../pcdet/models/backbones_3d/vfe/pillarnet_modules/lss_fpn.py:12)。

| 骨干阶段 | 稠密等效形状 | 运算 |
|---|---|---|
| Reader | B×32×320×320 | 实际保存稀疏非空Pillar |
| conv1 | B×32×320×320 | 两个稀疏残差块，首块为BasicBlockV |
| conv2 | B×64×160×160 | SparseConv3×3/stride2＋BN＋ReLU＋两个残差块 |
| conv3 | B×128×80×80 | SparseConv3×3/stride2＋BN＋ReLU＋两个残差块 |
| conv4 | 未执行 | 256通道stage仍注册，OUT_INDICES=[0,1,2]不使用它 |

这里是二维稀疏Pillar骨干；DS_FACTOR=4被传入kwargs，空间尺寸由实际stride与输出索引决定。

Neck真实尺寸：

    conv3上采样2倍：128×80×80 → 128×160×160
    与conv2拼接：64+128=192通道
    conv34：3×3 Conv192→128→128，得到128×160×160
    上采样2倍：128×320×320
    与conv1拼接：32+128=160通道
    conv23：3×3 Conv160→128→128
    输出 pillar_features_scattered：B×128×320×320

每个Neck卷积后均BN＋ReLU。以上拼接与输出已用生产FPN类的meta前向核对。
源码中Neck输出160×160的注释不适用于这份配置。
PillarNet.get_output_feature_dim返回64是旧接口信息，不能用它替代实际Neck输出维度128。
整个雷达分支在AMP训练外围强制使用FP32。

## 9. 图像F2V与高度压缩

代码：[FrustumToVoxelMultiScale](../pcdet/models/backbones_3d/vfe/image_vfe_modules/f2v/frustum_to_voxel_multi_scale.py:12)、
[FrustumGridGenerator](../pcdet/models/backbones_3d/vfe/image_vfe_modules/f2v/frustum_grid_generator.py:40)、
[Conv2DCollapse](../pcdet/models/backbones_3d/vfe/radar_occupancy_2d_v2.py:55)。

标定和三维增强决定采样网格B×320×320×31×3。
USE_DEPTH=false时每尺度二维特征先unsqueeze为B×64×1×H_l×W_l，直接grid_sample，
没有预测深度概率乘法。输出每尺度B×64×31×320×320。

四尺度逻辑上拼成256通道，再Conv3d1×1×1将256→128，BN3d＋ReLU，
得到voxel_features B×128×31×320×320。
实际实现按尺度切分卷积权重并相加，训练可checkpoint重算，不常驻显式256通道拼接体。

随后将高度并入通道，逻辑为B×3968×320×320（128×31=3968），
Conv2d1×1将3968→128，BN2d＋ReLU，得到spatial_features B×128×320×320。
代码按16个原通道（496个高度展开通道）分块相加，避免一次过宽卷积。

网格Z间距在FrustumGridGenerator内按5/31m重算；配置0.16m用于确定round后的31层。
原baseline没有启用后续深度实验的FACTORIZED_DEPTH、IMAGE_FLIP_AWARE等附加路径。

## 10. Consistency DSM

代码：[RadarOccupancy2DV2](../pcdet/models/backbones_3d/vfe/radar_occupancy_2d_v2.py:174)、
[ConsistencyDSM](../pcdet/models/backbones_3d/vfe/consistency_dsm.py:9)。

输入图像BEV、雷达BEV均为B×128×320×320。

雷达占用头启用串行ASPP（没有配置ASPP_DIAL）：

    1×1 Conv128→128＋BN＋ReLU
    3×3 Conv128→128，dilation=6/padding=6＋BN＋ReLU
    3×3 Conv128→64＋BN＋ReLU
    3×3 Conv64→1＋Sigmoid
    → P_r：B×1×320×320

图像占用头：

    1×1 Conv128→32＋GroupNorm(8,32)＋SiLU
    3×3 Depthwise Conv32→32＋GroupNorm(8,32)＋SiLU
    1×1 Conv32→1＋Sigmoid
    → P_i：B×1×320×320

只用原始雷达点构建二值XY支持图，不含RHGM副本或生成点；
5×5 max-pool膨胀后 S=0.25+0.75*support，同样为B×1×320×320。
该分辨率下5×5覆盖0.8×0.8m格区域，单轴最远格中心偏移0.32m。

令a=2P_r-1，b=2P_i-1，C=relu(a)*relu(b)-relu(-a)*relu(-b)。
共同前景产生正修正，共同背景产生负修正，跨模态意见不同则C=0。

    G_res=1+0.25*S*C
    blend=clip((已训练epoch数-2)/3,0,1)
    G=(1-blend)*P_r+blend*G_res
    F_image_out=F_image*G

前2轮保留原雷达占用乘法门控；2–5轮过渡；第5轮结束后完整残差门控，G在[0.75,1.25]。
门控只调制图像BEV，雷达BEV另行直达最终融合。
这不是对生成点增加来源计数的额外source-aware DSM。

雷达/图像占用头使用同一份GT框XY旋转足迹并集作为B×1×320×320目标。
L_occ=Focal(P_r,T)+0.25*Focal(P_i,T)，alpha=0.25、gamma=2，按像素平均。
GT只参与get_loss，不进入DSM门控的推理前向。

## 11. BEV融合、检测头与后处理

代码：[FusionAfterBEVSEDirect](../pcdet/models/fusion/fusion_after_bev_se_direct.py:17)、
[AnchorHeadSingle](../pcdet/models/dense_heads/anchor_head_single.py:7)、
[AnchorHeadTemplate](../pcdet/models/dense_heads/anchor_head_template.py:12)。

图像与雷达BEV拼接为B×256×320×320，Conv3×3 256→256＋BN＋ReLU。
SE为全局平均池化B×256×1×1 → Conv1×1 256→256 → Sigmoid，逐通道乘回；
这里没有常见SE的降维瓶颈。输出spatial_features_2d B×256×320×320。

每格3类×2个yaw锚框=6个anchor，格数320×320，所以每帧614400个anchor。
只有AnchorHeadSingle，没有二阶段ROI精修。

| 检测分支 | 1×1卷积输出 | permute后 | 解码/reshape后 |
|---|---|---|---|
| 分类 | B×18×320×320 | B×320×320×18 | B×614400×3 |
| 框回归 | B×42×320×320 | B×320×320×42 | B×614400×7 |
| 方向 | B×12×320×320 | B×320×320×12 | B×614400×2 |

Anchor尺寸长宽高：Car[3.9,1.6,1.56]，Pedestrian[0.8,0.6,1.73]，Cyclist[1.76,0.6,1.73]m；
yaw为0/1.57；feature_map_stride=1；ResidualCoder回归XYZ、长宽高、yaw共7维。
正/负IoU阈值：Car 0.6/0.45，Pedestrian和Cyclist 0.5/0.35。

分类Sigmoid Focal；框WeightedSmoothL1；方向两分类CE。
L_det=L_cls+2*L_box+0.2*L_dir；各分支内部还有正样本归一化等实现细节。
推理分数阈值0.1，class-agnostic GPU NMS阈值0.01，pre_max4096、post_max500。
每帧输出pred_boxes D×7、pred_scores D、pred_labels D，类别编号1/2/3。

## 12. 总损失、梯度与启用状态

代码：[CaDDN.get_training_loss](../pcdet/models/detectors/caddn.py:58)、
[train_one_epoch](../tools/train_utils/train_utils.py)、
[run_state_consistency_dsm_full.sh](../tools/research/run_state_consistency_dsm_full.sh)。

    L_total = L_det
            + L_radar_occupancy + 0.25*L_image_occupancy
            + 0.1*L_noise + 0.1*L_set
            + 0.1*L_reader_quality_BCE

质量BCE按可用教师权重归一化后逐帧平均；扩散项按有生成输出的帧平均。
不存在图像深度loss、参考深度直接loss、S1/表面loss或在线点语义分类loss。

| 路径 | 梯度/状态 |
|---|---|
| ResNet骨干参数 | 冻结；不是把整个ImageVFE冻结 |
| 图像64通道压缩层 | 检测与扩散损失可训练 |
| 扩散条件编码器、参考标量头、去噪器、Q/K/V | 从零初始化；噪声/集合损失和可微检测输入路径训练 |
| LiDAR教师、离线mask、离散关联/点分组/格索引 | 不反传 |
| 检测→生成几何 | 基线没有整体detach；通过XYZ、位移等连续Reader特征可反传 |
| 状态重采样选坐标 | detach；采样得到的图像特征与投影仍可训练 |
| Reader质量头 | 输入detach，预测概率用于检测时detach，仅质量BCE训练该头 |
| DSM支持图 | 原始点构图，no_grad；图像/雷达占用头可训练 |

四卡、每卡batch1、25轮、Adam OneCycle，峰值LR0.001、weight_decay0.01、梯度裁剪10；
AMP初始scale128，SyncBN。每轮训练结束保存checkpoint，15–25轮逐轮评估。
LiDAR、GT只在训练的损失/教师分支使用；推理仍依赖该基线的离线mask与实测前景缓存。

## 13. 本次核查的范围与容易混淆的点

实际验证：

- 本地train/val info图像尺寸全量统计：1216×1936。
- torchvision ResNet101 meta前向确认四层空间尺寸。
- 原Reader类CPU前向确认31→32及Pillar坐标布局。
- 原FPN类meta前向确认192→128、160→128和320×320输出。
- 原高度压缩、SE融合类meta前向确认3968→128、256×320×320输出。
- 没有运行CUDA全网络训练或重新评估AP；稀疏骨干和检测anchor维度由源码/config推导。

需要避免的误读：

1. Swin-L是离线分割源，ResNet101是在线检测图像骨干。
2. source_aware Reader是这份基线已有结构，不等于后来的source-aware DSM。
3. MASK=false控制DSM内的另一种空间mask路径，并不表示没用离线分割mask。
4. USE_DEPTH=false表示深度头不执行，不表示图像分支被关闭。
5. 4/8是DDIM时间步数，不是新增点数，也不是含状态刷新后的总去噪器调用数。
6. FPN和融合源码中部分160×160、旧通道注释不适用于OUT_INDICES=[0,1,2]。
7. 当前基线没有新方案的在线四类语义头、语义概率残差或检测几何整体detach。
