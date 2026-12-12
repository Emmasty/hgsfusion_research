"""E0 contract: online measured semantics, geometry-only generated slots."""
import unittest

import torch
from easydict import EasyDict

from pcdet.config import cfg_from_yaml_file
from test_local_point_set_diffusion import batch_with_cloud, build


class OnlineLiteTests(unittest.TestCase):
    def test_e0_config(self):
        cfg = EasyDict()
        cfg_from_yaml_file('tools/cfgs/hgsfusion/hgsfusion_vod_ospe_online_lite.yaml', cfg)
        self.assertFalse(cfg.DATA_CONFIG.ONLINE_FOREGROUND_FROM_RHGM)
        self.assertFalse(cfg.DATA_CONFIG.USE_OFFLINE_MASKS)
        self.assertNotIn('ONLINE_MASK_DIR', cfg.DATA_CONFIG)
        fusion = cfg.MODEL.FusionVFE
        self.assertTrue(fusion.ImageVFE.F2V.IMAGE_FLIP_AWARE)
        reader = fusion.RadarBackbone.READER
        self.assertTrue(reader.OSPE.ENABLED and reader.SHARED_POINT_ENCODER)
        self.assertTrue(reader.GEOMETRY_QUALITY.ENABLED and reader.OSPE.FOREGROUND_ONLY)
        self.assertFalse(reader.INCLUDE_FOREGROUND)
        self.assertNotIn('ONLINE_MASK_SEMANTIC', reader)
        self.assertTrue(fusion.RadarOccupancy.RSC_GATE.ENABLED)
        self.assertNotIn('CONSISTENCY_DSM', fusion.RadarOccupancy)
        diff = fusion.OnlineDiffusion
        self.assertFalse(diff.USE_OFFLINE_MASKS)
        self.assertEqual((diff.MAX_ANCHORS, diff.SAMPLES_PER_ANCHOR, diff.RAY_PROPOSAL_FACTOR),
                         (256, 4, 1))

    def test_no_mask_train_and_eval(self):
        torch.manual_seed(666)
        model = build(USE_OFFLINE_MASKS=False, RAY_PROPOSAL_FACTOR=1)
        for training in (True, False):
            batch = batch_with_cloud()
            batch.pop('diffusion_mask_class_map')
            batch.pop('diffusion_mask_score_map')
            if not training:
                batch.pop('diffusion_lidar_points')
            raw = batch['points'].clone()
            model.train(training)(batch)
            self.assertTrue(torch.equal(batch['points'][:len(raw)], raw))
            added = batch['points'][len(raw):]
            self.assertGreater(len(added), 0)
            self.assertEqual(added[:, 8:16].count_nonzero(), 0)
            self.assertEqual(batch['diffusion_groups'][0]['mask_score'].count_nonzero(), 0)
            if training:
                model.loss.backward()
                self.assertTrue(torch.isfinite(model.loss))

    def test_fail_on_offline_ranking(self):
        with self.assertRaisesRegex(ValueError, 'Mask-free'):
            build(USE_OFFLINE_MASKS=False, RAY_PROPOSAL_FACTOR=2)
