"""CPU tests for online 2D-mask semantic conditioning (Mode 1, soft/hard scores)."""
import ast
import copy
import math
import unittest
from unittest import mock

import torch
from torch import nn
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from test_online_lidar_geometry import OnlineRadarDiffusion, generator_config, load_module, synthetic_batch
from test_online_semantic_point_encoding import ROOT, OSPE, Reader
from test_source_aware_pillars import frame

MaskSem = load_module(
    'online_mask_semantic_test',
    'pcdet/models/backbones_3d/vfe/pillarnet_modules/online_mask_semantic.py',
).OnlineMaskSemanticConditioning


def make_reader(use_soft_score=True, dual_amax=True, sweep_mode='all', min_score=0.3,
                shared_point_encoder=True):
    cond = MaskSem(dict(
        MIN_SCORE=min_score,
        USE_SOFT_SCORE=use_soft_score,
        DUAL_AMAX=dual_amax,
        SWEEP_MODE=sweep_mode,
    ))
    return Reader(
        [32], .16, [0, -25.6, -3, 51.2, 25.6, 2],
        shared_point_encoder=shared_point_encoder,
        generated_pooling='weighted_max',
        include_foreground=True,
        quality_config=dict(ENABLED=True, TARGET_TYPE='gaussian', TARGET_SIGMA_M=.5),
        online_mask_semantic=cond,
    )


class OnlineMaskSemanticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(709)

    def test_projection_matches_diffusion_under_augmentation_and_flip_x(self):
        batch = synthetic_batch()
        angle = 0.25
        scale = 1.03
        aug = torch.tensor([
            [-scale * math.cos(angle), scale * math.sin(angle), 0., 0.],
            [-scale * math.sin(angle), -scale * math.cos(angle), 0., 0.],
            [0., 0., scale, 0.],
            [0., 0., 0., 1.],
        ], dtype=torch.float32)
        batch['lidar_aug_matrix'] = aug[None]
        batch['flip_x'] = torch.tensor([True])
        # Original unaugmented XYZ: [8, 0, 0] projects to u=32, v=24; [8, -0.3, 0] projects to u=33, v=24.
        orig = torch.tensor([[8., 0., 0., 1.], [8., -0.3, 0., 1.]])
        aug_xyz = (orig @ aug.T)[:, :3]
        points = torch.zeros(2, 17)
        points[:, :3] = aug_xyz
        points[:, -2:] = 1.0

        # Clear maps except the exact unflipped pixel for orig[1] (u=33, v=24).
        batch['diffusion_mask_class_map'].zero_()
        batch['diffusion_mask_score_map'].zero_()
        batch['diffusion_mask_class_map'][0, 24, 33] = 5
        batch['diffusion_mask_score_map'][0, 24, 33] = 204.0  # float-converted uint8 as in load_data_to_gpu

        module = MaskSem(dict(MIN_SCORE=0.3, USE_SOFT_SCORE=True))
        hit_idx, sem_8d, fg_weight, metrics = module(points, batch, 0)
        self.assertEqual(hit_idx.tolist(), [1])
        expected_score = 204.0 / 255.0
        torch.testing.assert_close(fg_weight, torch.tensor([expected_score]))
        expected_sem = torch.zeros(1, 8)
        expected_sem[0, 4] = expected_score
        torch.testing.assert_close(sem_8d, expected_sem)
        self.assertEqual(float(metrics['query_points']), 2.0)
        self.assertEqual(float(metrics['valid_points']), 2.0)
        self.assertEqual(float(metrics['hit_points']), 1.0)

    def test_mode1_soft_score_shared_encoder_aligns_with_generated_and_excludes_background(self):
        points, meta = frame()
        outside = points[:1].clone()
        outside[:, 1] = 24.0
        # 4 measured points: [0] hit, [1] below min_score, [2] background (cls=0), [3] out-of-FOV
        p_hit = points[1:2].clone()         # mixed pillar [9.01, 0.01, 0.], t=-1 -> px (32, 24)
        p_low = points[0:1].clone()
        p_low[:, 1] = 0.3                   # distinct pixel (31, 24)
        p_bg = points[0:1].clone()
        p_bg[:, 1] = -0.3                   # distinct pixel (33, 24)
        measured = torch.cat((p_hit, p_low, p_bg, outside), dim=0)
        all_points = torch.cat((measured, points[2:]), dim=0)

        batch = synthetic_batch()
        batch['diffusion_mask_class_map'].zero_()
        batch['diffusion_mask_score_map'].zero_()
        r2c, p2 = batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0]
        for idx_pt, cls_val, sc_val in ((0, 3, 204.0), (1, 1, 50.0), (2, 0, 240.0)):
            h = torch.cat((measured[idx_pt:idx_pt + 1, :3], torch.ones(1, 1)), 1)
            cam = h @ r2c.T
            proj = cam @ p2.T
            uv = (proj[:, :2] / cam[:, 2:3]).round().long()[0]
            batch['diffusion_mask_class_map'][0, uv[1], uv[0]] = cls_val
            batch['diffusion_mask_score_map'][0, uv[1], uv[0]] = sc_val

        model = make_reader(use_soft_score=True, dual_amax=True, sweep_mode='all').eval()
        before = all_points.clone()
        with (mock.patch.object(model.shared_encoder, 'forward', wraps=model.shared_encoder.forward) as enc,
              mock.patch.object(model.pillar_gate, 'forward', wraps=model.pillar_gate.forward) as gate,
              torch.no_grad()):
            features, _ = model.encode_pillars([all_points], [meta], batch)

        torch.testing.assert_close(all_points, before, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(features).all())
        enc_in = enc.call_args.args[0]
        # 4 raw + 1 mask copy + 2 generated = 7 rows
        self.assertEqual(enc_in.shape, (7, 31))
        # Raw rows [0:4] have [1, 0] provenance and zero semantics; copy row [4] has [0, 0] + soft score
        self.assertTrue((enc_in[:4, 19:28] == 0).all())
        self.assertTrue((enc_in[:4, 29:] == 1).all())
        copy_row = enc_in[4]
        expected_score = 204.0 / 255.0
        torch.testing.assert_close(copy_row[:19], enc_in[0, :19], rtol=0, atol=0)
        expected_sem = torch.zeros(8)
        expected_sem[2] = expected_score
        torch.testing.assert_close(copy_row[19:27], expected_sem, rtol=0, atol=0)
        torch.testing.assert_close(copy_row[27], torch.tensor(expected_score))
        self.assertEqual(float(copy_row[28]), 0.0)
        torch.testing.assert_close(copy_row[29:], torch.zeros(2), rtol=0, atol=0)
        # Gate real_count sum = 4 physical + 0.8 foreground weight
        gate_in = gate.call_args.args[0]
        torch.testing.assert_close(gate_in[:, -2].expm1().sum(), torch.tensor(4.0 + expected_score))
        self.assertEqual(model.metrics['pillar_real_points'], 4)
        self.assertEqual(model.metrics['pillar_foreground_points'], 1)
        self.assertAlmostEqual(model.metrics['online_mask_score_mean'], expected_score, places=5)

    def test_mode1_hard_score_matches_offline_rhgm_byte_for_byte(self):
        points, meta = frame()
        outside = points[:1].clone()
        outside[:, 1] = 24.0
        measured = torch.cat((points[:2], outside), dim=0)
        measured[0, 1] = -0.3  # Keep measured[0] on a separate pixel from measured[1].
        batch = synthetic_batch()
        batch['diffusion_mask_class_map'].zero_()
        batch['diffusion_mask_score_map'].zero_()
        r2c, p2 = batch['trans_lidar_to_cam'][0], batch['trans_cam_to_img'][0]
        h = torch.cat((measured[1:2, :3], torch.ones(1, 1)), 1)
        cam = h @ r2c.T
        proj = cam @ p2.T
        uv = (proj[:, :2] / cam[:, 2:3]).round().long()[0]
        batch['diffusion_mask_class_map'][0, uv[1], uv[0]] = 1
        batch['diffusion_mask_score_map'][0, uv[1], uv[0]] = 200.0

        model = make_reader(use_soft_score=False, dual_amax=True).eval()
        reference = copy.deepcopy(model)
        reference.online_mask_semantic = None

        copy_row = measured[1:2].clone()
        copy_row[:, 7:15] = 0.0
        copy_row[:, 7] = 1.0
        copy_row[:, -2:] = 0.0
        ref_points = torch.cat((measured, copy_row, points[2:]), dim=0)
        online_points = torch.cat((measured, points[2:]), dim=0)

        for reader, pts in ((model, online_points), (reference, ref_points)):
            with (mock.patch.object(reader.shared_encoder, 'forward', wraps=reader.shared_encoder.forward) as enc,
                  mock.patch.object(reader.pillar_gate, 'forward', wraps=reader.pillar_gate.forward) as gate,
                  torch.no_grad()):
                feat, idx = reader.encode_pillars([pts], [meta], batch)
            if reader is model:
                m_feat, m_idx, m_enc, m_gate = feat, idx, enc.call_args.args[0], gate.call_args.args[0]
            else:
                torch.testing.assert_close(m_idx, idx, rtol=0, atol=0)
                torch.testing.assert_close(m_feat, feat, rtol=0, atol=0)
                torch.testing.assert_close(m_enc, enc.call_args.args[0], rtol=0, atol=0)
                torch.testing.assert_close(m_gate, gate.call_args.args[0], rtol=0, atol=0)

    def test_zero_rng_shift_and_empty_or_no_hit_batches(self):
        rng_start = torch.random.get_rng_state()
        baseline = Reader([32], .16, [0, -25.6, -3, 51.2, 25.6, 2],
                          shared_point_encoder=True, generated_pooling='weighted_max',
                          include_foreground=True,
                          quality_config=dict(ENABLED=True, TARGET_TYPE='gaussian', TARGET_SIGMA_M=.5))
        rng_after_base = torch.random.get_rng_state()
        torch.random.set_rng_state(rng_start)
        online = make_reader()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_after_base))
        for p1, p2 in zip(baseline.parameters(), online.parameters()):
            torch.testing.assert_close(p1, p2, rtol=0, atol=0)

        batch = synthetic_batch()
        batch['diffusion_mask_class_map'].zero_()
        batch['diffusion_mask_score_map'].zero_()
        points = batch['points'][:, 1:].clone()
        feat, _ = online.train().encode_pillars([points, points[:0]], [None, None], batch)
        self.assertTrue(torch.isfinite(feat).all())
        feat.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in online.shared_encoder.parameters()))

    def test_mode2_inplace_and_config_builder_wiring(self):
        points, meta = frame()
        all_points = torch.cat((points[:2], points[2:]), dim=0)
        batch = synthetic_batch()
        model = make_reader(use_soft_score=True, dual_amax=False).eval()
        with (mock.patch.object(model.shared_encoder, 'forward', wraps=model.shared_encoder.forward) as enc,
              torch.no_grad()):
            feat, _ = model.encode_pillars([all_points], [meta], batch)
        self.assertTrue(torch.isfinite(feat).all())
        self.assertEqual(enc.call_args.args[0].shape, (4, 31))
        self.assertEqual(model.metrics['pillar_foreground_points'], 2)

        with self.assertRaisesRegex(ValueError, 'ONLINE_MASK_SEMANTIC'):
            Reader([32], .16, [0, -25.6, -3, 51.2, 25.6, 2], shared_point_encoder=True,
                   semantic_conditioning=OSPE({}), online_mask_semantic=MaskSem({}))

        cfg = cfg_from_yaml_file(str(ROOT / 'tools/cfgs/hgsfusion/hgsfusion_vod_online_mask_semantic.yaml'),
                                 EasyDict())
        self.assertFalse(cfg.DATA_CONFIG.USE_VIRTUAL_POINTS)
        self.assertFalse(cfg.DATA_CONFIG.ONLINE_FOREGROUND_FROM_RHGM)
        self.assertTrue(cfg.DATA_CONFIG.ONLINE_DIFFUSION)
        self.assertEqual((cfg.MODEL.FusionVFE.OnlineDiffusion.STEPS_TRAIN,
                          cfg.MODEL.FusionVFE.OnlineDiffusion.STEPS_EVAL), (4, 8))
        anchor_sel = cfg.MODEL.FusionVFE.OnlineDiffusion.ANCHOR_SELECTION
        self.assertTrue(anchor_sel.ENABLED)
        self.assertAlmostEqual(anchor_sel.FG_QUOTA_RATIO, 0.75)
        self.assertAlmostEqual(anchor_sel.MIN_MASK_SCORE, 0.3)
        self.assertAlmostEqual(anchor_sel.BEV_DEDUP_CELL_M, 0.0)
        reader_cfg = cfg.MODEL.FusionVFE.RadarBackbone.READER
        self.assertTrue(reader_cfg.SHARED_POINT_ENCODER)
        self.assertTrue(reader_cfg.ONLINE_MASK_SEMANTIC.ENABLED)
        self.assertTrue(reader_cfg.ONLINE_MASK_SEMANTIC.USE_SOFT_SCORE)
        self.assertTrue(reader_cfg.ONLINE_MASK_SEMANTIC.DUAL_AMAX)
        self.assertEqual(reader_cfg.ONLINE_MASK_SEMANTIC.SWEEP_MODE, 'all')

        tree = ast.parse((ROOT / 'pcdet/models/backbones_3d/vfe/pillarnet.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PillarNet')
        namespace = dict(nn=nn, torch=torch, SourceAwarePillarFeatureNet=Reader,
                         RadarQueryVisualResidual=object, OnlineSemanticPointEncoding=OSPE,
                         OnlineMaskSemanticConditioning=MaskSem)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), '<actual builder>', 'exec'), namespace)
        pillar = namespace['PillarNet'].__new__(namespace['PillarNet'])
        nn.Module.__init__(pillar)
        pillar.virtual, pillar.real_points_only = True, False
        pillar.build_reader(cfg.MODEL.FusionVFE.RadarBackbone)
        self.assertIsNotNone(pillar.reader.online_mask_semantic)
        self.assertTrue(pillar.reader.shared_point_encoder)
        self.assertTrue(pillar.reader.online_mask_semantic.use_soft_score)
        self.assertTrue(pillar.reader.online_mask_semantic.dual_amax)


class SoftQuotaAnchorSelectionTests(unittest.TestCase):
    PC_RANGE = [0, -25.6, -3, 51.2, 25.6, 2]

    def _make_diffusion(self, max_anchors=8, **anchor_kwargs):
        cfg = generator_config(
            INITIALIZATION='random',
            TRAIN_CONDITION_ENCODER=True,
            CANDIDATE_CONFIG=EasyDict(
                SEED=42, SIGMA_RANGE_M=0.4, SIGMA_AZ_DEG=1.0, SIGMA_EL_DEG=0.5, PATCH_SIZE=9
            ),
            MAX_ANCHORS=max_anchors,
            ANCHOR_SELECTION=EasyDict(anchor_kwargs),
        )
        cfg.pop('CHECKPOINT', None)
        return OnlineRadarDiffusion(cfg, self.PC_RANGE)

    def test_disabled_matches_legacy_selection_and_validates_config(self):
        with self.assertRaisesRegex(ValueError, 'FG_QUOTA_RATIO'):
            self._make_diffusion(ENABLED=True, FG_QUOTA_RATIO=1.2)
        with self.assertRaisesRegex(ValueError, 'MIN_MASK_SCORE'):
            self._make_diffusion(ENABLED=True, MIN_MASK_SCORE=-0.1)
        with self.assertRaisesRegex(ValueError, 'BEV_DEDUP_CELL_M'):
            self._make_diffusion(ENABLED=True, BEV_DEDUP_CELL_M=-0.5)

        batch = synthetic_batch()
        xyz = torch.linspace(5.0, 20.0, 20)[:, None].repeat(1, 3)
        xyz[:, 1:] = 0.0
        legacy = self._make_diffusion(max_anchors=8, ENABLED=False)

        legacy.eval()
        expected_eval = torch.linspace(0, 19, 8).long()
        self.assertTrue(torch.equal(legacy._select_anchors(xyz, batch, 0, None), expected_eval))

        legacy.train()
        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        expected_train = torch.randperm(20, generator=g1)[:8]
        self.assertTrue(torch.equal(legacy._select_anchors(xyz, batch, 0, g2), expected_train))

    def test_soft_quota_cap_eval_score_order_and_train_random_pool(self):
        # 10 anchors budget, 0.80 quota -> max 8 fg + 2 bg.
        diff = self._make_diffusion(max_anchors=10, ENABLED=True, FG_QUOTA_RATIO=0.80, MIN_MASK_SCORE=0.30)
        batch = synthetic_batch()
        batch['diffusion_mask_class_map'].zero_()
        batch['diffusion_mask_score_map'].zero_()

        # Build 12 foreground points at distinct u pixels (v=24) and 10 background points (v=10).
        # With synthetic_batch r2c & P2: x=8, z=0 -> depth=8; u = 32 - 3*y - 0.075, v = 24 - 3*z.
        fg_u = torch.arange(10, 22)
        fg_y = (32.0 - 0.075 - fg_u.float()) / 3.0
        fg_xyz = torch.stack((torch.full((12,), 8.0), fg_y, torch.zeros(12)), dim=1)
        scores_u8 = torch.tensor([90, 250, 110, 240, 120, 230, 130, 220, 140, 210, 150, 200], dtype=torch.float32)
        for u, sc in zip(fg_u.tolist(), scores_u8.tolist()):
            batch['diffusion_mask_class_map'][0, 24, u] = 1
            batch['diffusion_mask_score_map'][0, 24, u] = sc

        bg_u = torch.arange(10, 20)
        bg_y = (32.0 - 0.075 - bg_u.float()) / 3.0
        bg_xyz = torch.stack((torch.full((10,), 8.0), bg_y, torch.full((10,), 2.0)), dim=1)  # v = 18 (cls=0)
        xyz = torch.cat((fg_xyz, bg_xyz), dim=0)

        diff.eval()
        sel_eval = diff._select_anchors(xyz, batch, 0, None)
        self.assertEqual(len(sel_eval), 10)
        self.assertEqual(len(torch.unique(sel_eval)), 10)
        # Top-8 scores among indices 0..11 are [1, 3, 5, 7, 9, 11, 10, 8]; 2 linspace from bg 12..21 are [12, 21].
        expected_fg = {1, 3, 5, 7, 8, 9, 10, 11}
        expected_bg = {12, 21}
        self.assertEqual(set(sel_eval.tolist()), expected_fg | expected_bg)
        self.assertEqual(diff._frame_metrics['diffusion_anchor_fg_selected'], 8)
        self.assertEqual(diff._frame_metrics['diffusion_anchor_bg_selected'], 2)

        diff.train()
        gen = torch.Generator().manual_seed(99)
        sel_train = diff._select_anchors(xyz, batch, 0, gen)
        self.assertEqual(len(sel_train), 10)
        self.assertEqual(len(torch.unique(sel_train)), 10)
        self.assertEqual(sum(i < 12 for i in sel_train.tolist()), 8)
        self.assertEqual(sum(i >= 12 for i in sel_train.tolist()), 2)

    def test_rollover_when_fg_under_quota_and_flip_x_alignment(self):
        # 10 anchors budget, 0.75 quota -> max 7 fg; only 3 valid fg -> all 3 fg + 7 bg = 10.
        diff = self._make_diffusion(max_anchors=10, ENABLED=True, FG_QUOTA_RATIO=0.75, MIN_MASK_SCORE=0.30)
        batch = synthetic_batch()
        batch['flip_x'] = torch.tensor([True])
        batch['diffusion_mask_class_map'].zero_()
        batch['diffusion_mask_score_map'].zero_()

        # 3 valid fg (u=15,16,17), 1 low-score point (u=18, score 50/255 < 0.3), 12 bg points (v=18).
        fg_u = torch.tensor([15, 16, 17, 18])
        fg_y = (32.0 - 0.075 - fg_u.float()) / 3.0
        head_xyz = torch.stack((torch.full((4,), 8.0), fg_y, torch.zeros(4)), dim=1)
        for u in (15, 16, 17):
            batch['diffusion_mask_class_map'][0, 24, u] = 2
            batch['diffusion_mask_score_map'][0, 24, u] = 200.0
        batch['diffusion_mask_class_map'][0, 24, 18] = 2
        batch['diffusion_mask_score_map'][0, 24, 18] = 50.0  # below 0.30 threshold -> treated as non-mask

        bg_u = torch.arange(10, 22)
        bg_y = (32.0 - 0.075 - bg_u.float()) / 3.0
        bg_xyz = torch.stack((torch.full((12,), 8.0), bg_y, torch.full((12,), 2.0)), dim=1)
        # Note: _one_frame passes unaugmented xyz_all (already multiplied by inv_aug) into _select_anchors.
        xyz_all = torch.cat((head_xyz, bg_xyz), dim=0)

        for training in (False, True):
            diff.train(training)
            gen = torch.Generator().manual_seed(7) if training else None
            sel = diff._select_anchors(xyz_all, batch, 0, gen)
            self.assertEqual(len(sel), 10)
            self.assertTrue({0, 1, 2}.issubset(set(sel.tolist())))
            self.assertEqual(diff._frame_metrics['diffusion_anchor_fg_selected'], 3)
            self.assertEqual(diff._frame_metrics['diffusion_anchor_bg_selected'], 7)

    def test_bev_dedup_and_fallback_fill_to_budget(self):
        # 6 anchors budget, BEV dedup 0.5m: 6 fg points all inside one 0.5m cell + 2 bg points ->
        # dedup picks best 1 fg, takes all 2 bg, and fills remaining 3 from dedup-dropped fg to keep budget=6.
        diff = self._make_diffusion(
            max_anchors=6, ENABLED=True, FG_QUOTA_RATIO=0.75, MIN_MASK_SCORE=0.30, BEV_DEDUP_CELL_M=0.5
        )
        batch = synthetic_batch()
        batch['diffusion_mask_class_map'].zero_()
        batch['diffusion_mask_score_map'].zero_()
        batch['diffusion_mask_class_map'][0, 24, 31:34] = 1
        batch['diffusion_mask_score_map'][0, 24, 32] = 240.0
        batch['diffusion_mask_score_map'][0, 24, 31] = 180.0
        batch['diffusion_mask_score_map'][0, 24, 33] = 180.0

        fg_cluster = torch.tensor([
            [8.02, 0.00, 0.0],
            [8.05, 0.02, 0.0],
            [8.08, -0.02, 0.0],
            [8.10, 0.01, 0.0],
            [8.12, -0.01, 0.0],
            [8.15, 0.00, 0.0],
        ])
        bg_pts = torch.tensor([[12.0, 0.0, 2.0], [14.0, 0.0, 2.0]])
        xyz = torch.cat((fg_cluster, bg_pts), dim=0)

        diff.eval()
        sel = diff._select_anchors(xyz, batch, 0, None)
        self.assertEqual(len(sel), 6)
        self.assertEqual(len(torch.unique(sel)), 6)
        self.assertTrue({6, 7}.issubset(set(sel.tolist())))


if __name__ == '__main__':
    unittest.main()
