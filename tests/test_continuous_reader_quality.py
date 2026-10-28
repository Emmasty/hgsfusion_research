"""Continuous geometry BCE targets, reductions, gradient isolation and config."""
import ast
import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F
from easydict import EasyDict

from test_source_aware_pillars import Reader, frame
from test_s1_quality_training import with_targets
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/research'))
from check_diffusion_hgsfusion_backend import ROOT, SHARED_CONFIG, assert_backend_matches
from pcdet.config import cfg_from_yaml_file


def soft_reader(**overrides):
    config = dict(ENABLED=True, TARGET_TYPE='gaussian', TARGET_SIGMA_M=.5,
                  DEPTH_TOLERANCE_M=.5, LOSS_WEIGHT=.1)
    config.update(overrides)
    return Reader([32], .16, [0, -25.6, -3, 51.2, 25.6, 2],
                  quality_config=config, shared_point_encoder=True,
                  generated_pooling='weighted_max', include_foreground=True)


class ContinuousQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_continuous_target_values_boundary_and_detachment(self):
        reader = soft_reader()
        error = torch.tensor([0., .1, .49, .5, .51, 1., 20.], requires_grad=True)
        target = reader._quality_target(error)
        self.assertFalse(target.requires_grad)
        torch.testing.assert_close(target, torch.tensor([
            1., math.exp(-.02), math.exp(-.4802), math.exp(-.5),
            math.exp(-.5202), math.exp(-2.), 0.]))
        self.assertTrue(torch.isfinite(target).all())
        self.assertLess(float(target[2] - target[4]), .025)
        self.assertTrue((target[:-1] > target[1:]).all())
        # Diagnostic tolerance cannot alter a continuous supervision target.
        torch.testing.assert_close(target, soft_reader(DEPTH_TOLERANCE_M=2.)._quality_target(error))

    def test_three_teachers_use_soft_bce_with_original_mass_and_warmup(self):
        points, original = frame()
        errors = torch.tensor([.49, .51], requires_grad=True)
        weights = torch.tensor([.4, .8])
        for source in ('direct', 'weak', 'surface'):
            with self.subTest(source=source):
                reader = soft_reader().train()
                meta = with_targets(original, weight=(0., 0.))
                meta[f'quality_{source}_error'] = errors
                meta[f'quality_{source}_weight'] = weights
                if source == 'weak':
                    meta['quality_weak_valid'] = torch.ones(2, dtype=torch.bool)
                if source == 'surface':
                    meta.update(quality_surface_valid=torch.ones(2, dtype=torch.bool),
                                quality_surface_uncertainty=torch.tensor([.2, .2]),
                                quality_surface_coefficient=.25)
                logits = torch.tensor([1.5, -.7], requires_grad=True)
                metrics = reader._quality_supervision(logits, [points], [meta], [2])
                target = torch.exp(-.5 * (errors.detach() / .5).square())
                normalizer = weights.sum() if source == 'direct' else 2
                coefficient = .1 * (1. if source == 'direct' else .25)
                expected = coefficient * (F.binary_cross_entropy_with_logits(
                    logits, target, reduction='none') * weights).sum() / normalizer
                torch.testing.assert_close(reader.get_quality_loss(), expected)
                reader.get_quality_loss().backward()
                torch.testing.assert_close(logits.grad,
                    coefficient * weights / normalizer * (logits.detach().sigmoid() - target))
                self.assertIsNone(errors.grad)
                self.assertEqual(metrics[f'reader_quality_{source}_count'], 2)
                if source == 'direct':
                    self.assertAlmostEqual(metrics['reader_quality_target_mean'], float(target.mean()))
                    self.assertAlmostEqual(metrics['reader_quality_target_mse'],
                        float((logits.detach().sigmoid() - target).square().mean()))
                    self.assertNotIn('reader_quality_accuracy', metrics)
                    self.assertNotIn('reader_quality_brier', metrics)

    def test_zero_weight_and_missing_teachers_do_not_create_negatives(self):
        reader = soft_reader().train()
        points, meta = frame()
        meta = with_targets(meta, direct=(.1, 10.), weight=(1., 0.))
        logits = torch.tensor([0., 2.], requires_grad=True)
        metrics = reader._quality_supervision(logits, [points], [meta], [2])
        reader.get_quality_loss().backward()
        self.assertLess(float(logits.grad[0]), 0.)
        self.assertEqual(float(logits.grad[1]), 0.)
        self.assertEqual(metrics['reader_quality_direct_count'], 1)
        reader.zero_grad(set_to_none=True)
        reader.encode_pillars([points[:0]], [None])
        self.assertEqual(float(reader.get_quality_loss()), 0.)
        reader.get_quality_loss().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in reader.reliability.parameters()))

    def test_head_gradient_isolation_and_lidar_free_inference_are_preserved(self):
        reader = soft_reader().train()
        points, meta = frame()
        points.requires_grad_()
        meta = with_targets(meta)
        features, indices = reader.encode_pillars([points], [meta])
        features.square().mean().backward(retain_graph=True)
        self.assertTrue(all(p.grad is None for p in reader.reliability.parameters()))
        self.assertGreater(float(points.grad[2:, :3].abs().sum()), 0.)
        reader.zero_grad(set_to_none=True)
        points.grad = None
        reader.get_quality_loss().backward()
        self.assertIsNone(points.grad)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in reader.reliability.parameters()))
        self.assertTrue(all(p.grad is None for p in reader.shared_encoder.parameters()))
        reader.eval()
        _, no_teacher = frame()
        with torch.no_grad():
            prediction, predicted_indices = reader.encode_pillars([points], [no_teacher])
        torch.testing.assert_close(prediction, features, rtol=0, atol=0)
        torch.testing.assert_close(indices, predicted_indices)

    def test_checkpoint_compatibility_and_inference_do_not_depend_on_target_mode(self):
        soft = soft_reader().eval()
        hard = soft_reader(TARGET_TYPE='hard').eval()
        hard.load_state_dict(soft.state_dict(), strict=True)
        points, meta = frame()
        with torch.no_grad():
            a, ai = soft.encode_pillars([points], [meta])
            b, bi = hard.encode_pillars([points], [meta])
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(ai, bi)

    def test_invalid_config_and_active_training_config(self):
        for overrides in (dict(TARGET_TYPE='unknown'), dict(TARGET_SIGMA_M=0),
                          dict(TARGET_SIGMA_M=-.5), dict(TARGET_SIGMA_M=float('nan'))):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                soft_reader(**overrides)
        cfg = cfg_from_yaml_file(str(SHARED_CONFIG), EasyDict())
        quality = cfg.MODEL.FusionVFE.RadarBackbone.READER.GEOMETRY_QUALITY
        self.assertEqual(quality.TARGET_TYPE, 'gaussian')
        self.assertEqual(quality.TARGET_SIGMA_M, .5)
        self.assertEqual(quality.LOSS_WEIGHT, .1)
        self.assertTrue(assert_backend_matches(cfg)['diffusion_frontend_preserved'])
        # Apart from the approved quality target, scratch init and reference loss,
        # retain the prior experiment's model/data/optimizer settings.
        previous = ROOT / ('output/cfgs/hgsfusion/' + SHARED_CONFIG.stem +
            '/diffusion_shared_reader_full_20261023-021548/source_snapshot') / SHARED_CONFIG.relative_to(ROOT)
        if previous.is_file():
            old = cfg_from_yaml_file(str(previous), EasyDict())
            comparable = copy.deepcopy(cfg)
            quality = comparable.MODEL.FusionVFE.RadarBackbone.READER.GEOMETRY_QUALITY
            quality.pop('TARGET_TYPE')
            quality.pop('TARGET_SIGMA_M')
            online = comparable.MODEL.FusionVFE.OnlineDiffusion
            online.pop('INITIALIZATION')
            online.pop('CANDIDATE_CONFIG')
            online.pop('REFERENCE_DEPTH_SUPERVISION')
            online.CHECKPOINT = old.MODEL.FusionVFE.OnlineDiffusion.CHECKPOINT
            self.assertEqual(comparable, old)

    def test_training_logger_accepts_continuous_metrics_without_binary_brier(self):
        tree = ast.parse((ROOT / 'tools/train_utils/train_utils.py').read_text())
        block = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Constant)
            and node.test.left.value == 'reader_quality_loss')
        for mode in ('gaussian', 'hard'):
            reader = soft_reader(TARGET_TYPE=mode).train()
            points, meta = frame()
            reader.encode_pillars([points], [with_targets(meta)])
            lines = []
            logger = SimpleNamespace(info=lambda template, *args: lines.append(template % args))
            exec(compile(ast.Module(body=[block], type_ignores=[]), '<production quality logging>', 'exec'),
                 dict(tb_dict=reader.metrics, logger=logger))
            self.assertTrue(lines)
            self.assertIn('target MSE' if mode == 'gaussian' else 'Brier', lines[0])


if __name__ == '__main__':
    unittest.main()
