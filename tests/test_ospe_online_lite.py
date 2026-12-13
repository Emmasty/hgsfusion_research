"""Online measured semantics with and without Swin-L guidance for generated points."""
import unittest

import torch
from easydict import EasyDict

from pcdet.config import cfg_from_yaml_file
from test_local_point_set_diffusion import batch_with_cloud, build


class OnlineLiteTests(unittest.TestCase):
    def test_mask_default_and_no_mask_control(self):
        for use_mask in (True, False):
            with self.subTest(use_mask=use_mask):
                self.check_config(use_mask)

    def check_config(self, use_mask):
        cfg = EasyDict()
        suffix = '' if use_mask else '_no_mask'
        cfg_from_yaml_file(f'tools/cfgs/hgsfusion/hgsfusion_vod_ospe_online_lite{suffix}.yaml', cfg)
        self.assertFalse(cfg.DATA_CONFIG.ONLINE_FOREGROUND_FROM_RHGM)
        self.assertIs(cfg.DATA_CONFIG.USE_OFFLINE_MASKS, use_mask)
        self.assertEqual(bool(cfg.DATA_CONFIG.get('ONLINE_MASK_DIR')), use_mask)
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
        self.assertIs(diff.USE_OFFLINE_MASKS, use_mask)
        self.assertFalse(diff.get('ANCHOR_SELECTION', {}).get('ENABLED', False))
        self.assertEqual(diff.RAY_IMAGE_WEIGHT, .25 if use_mask else 0.)
        self.assertEqual((diff.MAX_ANCHORS, diff.SAMPLES_PER_ANCHOR, diff.RAY_PROPOSAL_FACTOR),
                         (256, 4, 2 if use_mask else 1))

    def test_mask_semantics_reach_generated_reader_slots(self):
        from test_online_semantic_point_encoding import reader
        torch.manual_seed(666)
        model = build(USE_OFFLINE_MASKS=True, RAY_PROPOSAL_FACTOR=2, RAY_IMAGE_WEIGHT=.25)
        batch = batch_with_cloud()
        batch.pop('diffusion_lidar_points')
        batch['diffusion_mask_class_map'].fill_(3)
        original = batch['points'].clone()
        model.eval()(batch)
        torch.testing.assert_close(original, batch['points'][:len(original)])
        meta = batch['diffusion_groups'][0]
        generated = reader()._frame_features(batch['points'][:, 1:], meta)[3]
        self.assertGreater(len(generated), 0)
        expected = torch.full_like(generated[:, 27], 180 / 255)
        torch.testing.assert_close(generated[:, 27], expected)
        torch.testing.assert_close(generated[:, 21], expected)
        torch.testing.assert_close(generated[:, 19:27].sum(1), expected)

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

    def test_raw_max_preserves_measured_features_and_count(self):
        from test_online_semantic_point_encoding import OSPE, config, data, reader
        torch.manual_seed(211)
        batch = data()
        points = batch['points'][:, 1:]
        module = reader(OSPE(config(FOREGROUND_ONLY=True, SWEEP_MODE='all'))).train()
        conditioned, indices = module.encode_pillars([points], [None], batch)
        base = reader()
        base.shared_encoder.load_state_dict(module.shared_encoder.state_dict())
        raw, _ = base.encode_pillars([points], [None])
        module.ospe.preserve_raw_max = True
        fused, actual_indices = module.encode_pillars([points], [None], batch)
        torch.testing.assert_close(actual_indices, indices)
        torch.testing.assert_close(fused, torch.maximum(raw, conditioned))
        self.assertTrue((fused > conditioned).any())
        self.assertEqual(module.metrics['pillar_real_points'], len(points))
        self.assertEqual(module.metrics['pillar_foreground_points'], 0)
        fused.square().sum().backward()
        self.assertGreater(module.ospe.classifier[-1].weight.grad.abs().sum().item(), 0)
        with self.assertRaisesRegex(ValueError, 'PRESERVE_RAW_MAX'):
            OSPE(config(PRESERVE_RAW_MAX='False'))

    def test_validation_keeps_both_areas_and_legacy_roi_keys(self):
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import patch
        from pcdet.datasets.kitti.vod_dataset import VODDataset, vod_utils

        def evaluate(gt, dt, classes, pr_detail_dict, custom_method):
            area, value = ('roi', .8) if custom_method == 3 else ('entire_area', .6)
            precision = np.zeros((3, 1, 2, 41))
            precision[:, 0, 1, :] = value
            precision[0, 0, 1, -1] = 0
            pr_detail_dict['3d'] = precision
            return {area: {f'{name}_3d_all': value * 100 for name in ('Car', 'Pedestrian', 'Cyclist')}}

        dataset = SimpleNamespace(kitti_infos=[{'annos': {}}])
        with patch.object(vod_utils, 'get_official_eval_result', side_effect=evaluate):
            _, metrics = VODDataset.evaluation(dataset, [{}], [])
        self.assertEqual(metrics['Car_3d_all'], metrics['ROI/Car_AP11'])
        self.assertEqual(metrics['EAA/mAP11'], 60.)
        self.assertEqual(metrics['ROI/mAP11'], 80.)
        self.assertAlmostEqual(metrics['ROI/Car_AP40'], 78.)
        self.assertEqual(metrics['ROI/Car_nonzero_bins'], 40)
