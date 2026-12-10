import spconv.utils
import torch
import torch.nn as nn
from spconv.pytorch import functional as fsp
from pcdet.models.backbones_3d.vfe.pillarnet_modules.dynamic_pillar_encoder import DynamicPillarFeatureNet
from pcdet.models.backbones_3d.vfe.pillarnet_modules.source_aware_pillar_encoder import SourceAwarePillarFeatureNet
from pcdet.models.backbones_3d.vfe.pillarnet_modules.radar_query_visual_residual import RadarQueryVisualResidual
from pcdet.models.backbones_3d.vfe.pillarnet_modules.online_semantic_point_encoding import OnlineSemanticPointEncoding
from pcdet.models.backbones_3d.vfe.pillarnet_modules.online_mask_semantic import OnlineMaskSemanticConditioning
from pcdet.models.backbones_3d.vfe.pillarnet_modules.pcnres18 import SpMiddlePillarEncoder18
from pcdet.models.backbones_3d.vfe.pillarnet_modules.rpn import RPNV2
from pcdet.models.backbones_3d.vfe.pillarnet_modules.lss_fpn import FPN_LSS

class PillarNet(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.module_name_list = ['reader', 'backbone', 'neck']
        self.virtual = model_cfg.READER.get('USE_VIRTUAL_POINT', False)
        self.real_points_only = bool(model_cfg.get('REAL_POINTS_ONLY', False))
        self.output_spatial_feature = self.model_cfg.get('OUTPUT_SPATIAL_FEATURES', False)
        for module_name in self.module_name_list:
            getattr(self, 'build_%s' % module_name)(
                model_cfg=model_cfg
            )

    def build_reader(self, model_cfg):
        self.source_aware_reader = model_cfg.READER.get('ENCODING_TYPE', 'split') == 'source_aware'
        if self.source_aware_reader:
            if self.real_points_only or not self.virtual:
                raise ValueError('source_aware reader requires virtual points and REAL_POINTS_ONLY=False')
            if model_cfg.READER.get('DATASET', 'vod') != 'vod':
                raise ValueError('source_aware reader currently supports the VoD point layout only')
            if model_cfg.READER.NUM_FILTERS[-1] != model_cfg.BACKBONE.IN_PLANES:
                raise ValueError('Reader output channels must match backbone input channels')
            visual_cfg = model_cfg.READER.get('RADAR_QUERY_VISUAL_RESIDUAL', {})
            visual_residual = (RadarQueryVisualResidual(model_cfg.READER.NUM_FILTERS[-1], visual_cfg)
                               if visual_cfg.get('ENABLED', False) else None)
            ospe_cfg = model_cfg.READER.get('OSPE', {})
            ospe = OnlineSemanticPointEncoding(ospe_cfg) if ospe_cfg.get('ENABLED', False) else None
            mask_sem_cfg = model_cfg.READER.get('ONLINE_MASK_SEMANTIC', {})
            online_mask_semantic = (OnlineMaskSemanticConditioning(mask_sem_cfg)
                                    if mask_sem_cfg.get('ENABLED', False) else None)
            self.reader = SourceAwarePillarFeatureNet(
                num_filters=model_cfg.READER.NUM_FILTERS,
                pillar_size=model_cfg.READER.PILLAR_SIZE,
                pc_range=model_cfg.READER.PC_RANGE,
                gate_init=model_cfg.READER.get('GENERATED_GATE_INIT', 0.1),
                quality_config=model_cfg.READER.get('GEOMETRY_QUALITY', None),
                shared_point_encoder=model_cfg.READER.get('SHARED_POINT_ENCODER', False),
                generated_pooling=model_cfg.READER.get('GENERATED_POOLING', 'weighted_mean'),
                include_foreground=model_cfg.READER.get('INCLUDE_FOREGROUND', False),
                visual_residual=visual_residual, semantic_conditioning=ospe,
                online_mask_semantic=online_mask_semantic)
            return
        self.reader = DynamicPillarFeatureNet(
            num_input_features=model_cfg.READER.NUM_INPUT_FEATURES,
            num_filters=model_cfg.READER.NUM_FILTERS,
            pillar_size=model_cfg.READER.PILLAR_SIZE,
            pc_range=model_cfg.READER.PC_RANGE,
            virtual=self.virtual,
            encoding_type=self.model_cfg.READER.get('ENCODING_TYPE', 'split'),
            dataset=self.model_cfg.READER.get('DATASET', 'vod')
        )
    
    def build_backbone(self, model_cfg):
        self.backbone = SpMiddlePillarEncoder18(
            in_planes=model_cfg.BACKBONE.IN_PLANES,
            ds_factor=model_cfg.BACKBONE.DS_FACTOR,
            out_indices=model_cfg.BACKBONE.get('OUT_INDICES', [1, 2, 3])
        )

    def build_neck(self, model_cfg):
        self.neck = FPN_LSS(
            in_channels=model_cfg.NECK.IN_CHANNELS,
            out_channels=model_cfg.NECK.OUT_CHANNELS,
            scale_factor=model_cfg.NECK.SCALE_FACTOR,
            extra_upsample=None,
        )

    def get_output_feature_dim(self):
        return 64

    def forward(self, batch_dict):
        # The custom pillar CUDA scatter kernels only support float32. Keep the
        # radar branch in FP32 when the outer training loop enables AMP; the
        # memory-heavy image/voxel branch remains under autocast.
        with torch.cuda.amp.autocast(enabled=False):
            batch_size = int(batch_dict['batch_size'])
            input_points = batch_dict['points']
            if self.real_points_only:
                input_points = input_points[input_points[:, -2] > 0.5]
            points = []
            for i in range(batch_size):
                mask = input_points[:, 0] == i
                points.append(input_points[mask][:, 1:].float())

            input_dict = dict(points=points)
            if self.source_aware_reader:
                input_dict['diffusion_groups'] = batch_dict.get('diffusion_groups', [None] * batch_size)
                if (self.reader.radar_query_visual_residual is not None or
                        self.reader.ospe is not None or
                        self.reader.online_mask_semantic is not None):
                    input_dict['visual_context'] = batch_dict
            sp_tensor = self.reader(input_dict)
            features_backbone = self.backbone(sp_tensor)
            if self.output_spatial_feature:
                batch_dict['spatial_features_2d'] = self.neck(features_backbone)
            else:
                batch_dict['pillar_features_scattered'] = self.neck(features_backbone) # [2, 128, 160, 160]
        return batch_dict
