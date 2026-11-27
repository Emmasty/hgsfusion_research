"""Independent OSPE encoders, foreground layout, weighted CE and geometry flow."""
import copy
from unittest import mock
import unittest

import torch
from torch.nn import functional as F

from test_online_semantic_point_encoding import OSPE, Reader, config, data, inputs
from test_optimizer_parameter_coverage import build_optimizer, config as optimizer_config


def make_reader(shared=False, ospe_config=None, quality=False):
    conditioning = OSPE(config(FOREGROUND_ONLY=True, SWEEP_MODE='all',
                               CLASS_WEIGHTS=[.1, 1., 2., 2.], **(ospe_config or {})))
    return Reader([32], .16, [0, -25.6, -3, 51.2, 25.6, 2],
        shared_point_encoder=shared, generated_pooling='weighted_max', include_foreground=True,
        quality_config=dict(ENABLED=quality, TARGET_TYPE='gaussian', TARGET_SIGMA_M=.5),
        semantic_conditioning=conditioning)


class IndependentOSPETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(601)

    def test_split_copies_initial_weights_without_shifting_rng_or_downstream_parameters(self):
        start = torch.random.get_rng_state()
        shared = make_reader(shared=True, quality=True)
        expected_rng = torch.random.get_rng_state()
        torch.random.set_rng_state(start)
        separate = make_reader(quality=True)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_rng))
        self.assertEqual(sum(p.numel() for p in separate.parameters()) -
                         sum(p.numel() for p in shared.parameters()), 1056)
        for name, parameter in shared.state_dict().items():
            if name.startswith('shared_encoder.'):
                suffix = name.removeprefix('shared_encoder.')
                torch.testing.assert_close(parameter, separate.real_encoder.state_dict()[suffix], rtol=0, atol=0)
                torch.testing.assert_close(parameter, separate.generated_encoder.state_dict()[suffix], rtol=0, atol=0)
            else:
                torch.testing.assert_close(parameter, separate.state_dict()[name], rtol=0, atol=0)
        for a, b in zip(separate.real_encoder.parameters(), separate.generated_encoder.parameters()):
            self.assertIsNot(a, b)
            self.assertNotEqual(a.data_ptr(), b.data_ptr())
        from test_source_aware_pillars import frame
        points, meta = frame()
        batch = data()
        with torch.no_grad():
            expected, expected_indices = shared.eval().encode_pillars([points], [meta], batch)
            actual, actual_indices = separate.eval().encode_pillars([points], [meta], batch)
        torch.testing.assert_close(actual_indices, expected_indices)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        generated_before = separate.generated_encoder[0].weight.detach().clone()
        with torch.no_grad():
            separate.real_encoder[0].weight[:, 19].add_(1)
        torch.testing.assert_close(separate.generated_encoder[0].weight, generated_before, rtol=0, atol=0)

    def test_legacy_nonshared_reader_retains_ten_and_twenty_nine_dimensions(self):
        legacy = Reader([32], .16, [0, -25.6, -3, 51.2, 25.6, 2])
        self.assertFalse(legacy.full_point_layout)
        self.assertEqual(legacy.real_encoder[0].in_features, 10)
        self.assertEqual(legacy.generated_encoder[0].in_features, 29)
        self.assertFalse(hasattr(legacy, 'shared_encoder'))

    def test_disabling_ospe_preserves_full_encoder_layout_for_ablation(self):
        module = Reader([32], .16, [0, -25.6, -3, 51.2, 25.6, 2],
            shared_point_encoder=False, include_foreground=True)
        self.assertTrue(module.full_point_layout)
        self.assertEqual(module.real_encoder[0].in_features, 31)
        self.assertEqual(module.generated_encoder[0].in_features, 31)
        batch = data()
        result, _ = module.encode_pillars([batch['points'][:, 1:]], [None])
        self.assertTrue(torch.isfinite(result).all())
        self.assertIsNone(module.ospe)

    def test_foreground_probabilities_and_query_validity_are_distinct_from_type_and_existence(self):
        for mode in ('direct', 'learned'):
            batch = data()
            points = batch['points'][:, 1:].clone()
            points[1, 1] = 24.  # In detector bounds, outside the image.
            initial = inputs(points)
            module = OSPE(config(FOREGROUND_ONLY=True, SWEEP_MODE='all', EMBEDDING_MODE=mode)).eval()
            probability = torch.tensor([.95, .02, .02, .01])
            with torch.no_grad():
                module.classifier[-1].weight.zero_()
                module.classifier[-1].bias.copy_(probability.log())
            output, _, _ = module(initial, points, batch, 0)
            torch.testing.assert_close(output[[0, 2], 19:22], probability[1:].expand(2, -1))
            self.assertTrue((output[:, 22:27] == 0).all())
            self.assertTrue((output[:, 27] == 0).all())  # Background argmax.
            torch.testing.assert_close(output[:, 28], torch.tensor([1., 0., 1.]))
            self.assertEqual(float(output[1, 19:27].abs().sum()), 0.)
            self.assertGreater(float(output[0, 19:27].abs().sum()), 0.)  # No 0.1 hard cutoff.
            torch.testing.assert_close(output[:, :19], initial[:, :19], rtol=0, atol=0)
            torch.testing.assert_close(output[:, 29:], initial[:, 29:], rtol=0, atol=0)
            with torch.no_grad():
                module.classifier[-1].bias.copy_(torch.tensor([100., -100., -100., -100.]))
            background = module(initial, points, batch, 0)[0]
            self.assertEqual(float(background[:, 19:27].abs().sum()), 0.)
            self.assertEqual(float(background[0, 28]), 1.)
            self.assertEqual(float(background[1, 28]), 0.)

    def test_four_class_loss_matches_normalized_class_weights_and_gradients(self):
        batch = data()
        points = batch['points'][:, 1:].clone()
        points = torch.cat((points, points[:1]))
        points[:, 6] = 0
        labels = torch.arange(4)
        module = OSPE(config(FOREGROUND_ONLY=True, CLASS_WEIGHTS=[.1, 1., 2., 2.])).train()
        with torch.no_grad():
            module.classifier[-1].weight.zero_()
            module.classifier[-1].bias.copy_(torch.tensor([-.5, .3, -.8, .1]))
        with mock.patch.object(module, '_labels', return_value=labels):
            _, loss, _ = module(inputs(points), points, batch, 0)
        reference = module.classifier[-1].bias.detach().clone().requires_grad_()
        weights = torch.tensor([.1, 1., 2., 2.])
        expected = .1 * (F.cross_entropy(reference.expand(4, -1), labels, reduction='none') * weights).sum() / weights.sum()
        torch.testing.assert_close(loss, expected)
        loss.backward(); expected.backward()
        torch.testing.assert_close(module.classifier[-1].bias.grad, reference.grad)
        self.assertEqual(OSPE(config()).class_weights, (.1, 1., 1., 1.))
        for bad in ([1., 2.], [0., 1., 2., 2.], [.1, 1., float('nan'), 2.], [.1, 1., True, 2.]):
            with self.assertRaisesRegex(ValueError, 'CLASS_WEIGHTS'):
                OSPE(config(CLASS_WEIGHTS=bad))

    def test_generation_input_quality_and_geometry_gradients_survive_independent_encoding(self):
        from test_local_point_set_diffusion import build, batch_with_cloud
        generator = build(IMAGE_DROPOUT=0.).train()
        batch = generator(batch_with_cloud())
        batch['gt_boxes'] = torch.tensor([[[8., 0., 0., 4., 2., 2., 0., 1.]]])
        model = make_reader(ospe_config=dict(IMAGE_CHANNELS=[f.shape[1] for f in batch['features']]), quality=True).train()
        points = batch['points'][:, 1:]
        before_points = batch['points'].detach().clone()
        before_groups = copy.deepcopy([{k:v.detach().clone() if torch.is_tensor(v) else v for k,v in g.items()}
                                       for g in batch['diffusion_groups']])
        frame = model._frame_features(points, batch['diffusion_groups'][0])
        generated29 = frame[3].detach().clone()
        observed = {}
        handles = []
        for name in ('real_encoder', 'generated_encoder', 'reliability'):
            handles.append(getattr(model, name).register_forward_pre_hook(
                lambda _, args, key=name: observed.__setitem__(key, args[0].detach().clone())))
        features, _ = model.encode_pillars([points], batch['diffusion_groups'], batch)
        for handle in handles: handle.remove()
        self.assertEqual(observed['real_encoder'].shape[1], 31)
        torch.testing.assert_close(observed['generated_encoder'][:, :29], generated29, rtol=0, atol=0)
        torch.testing.assert_close(observed['generated_encoder'][:, 29:], torch.tensor([0., 1.]).expand(len(generated29), -1))
        torch.testing.assert_close(observed['reliability'], generated29, rtol=0, atol=0)
        torch.testing.assert_close(batch['points'].detach(), before_points, rtol=0, atol=0)
        for name,value in before_groups[0].items():
            if torch.is_tensor(value):torch.testing.assert_close(batch['diffusion_groups'][0][name].detach(), value, rtol=0, atol=0)
        self.assertEqual(model.reliability[0].in_features, 29)
        self.assertEqual(model.metrics['pillar_real_points'], int((points[:, -2] > .5).sum()))
        loss = features.square().mean() + model.get_semantic_loss() + model.get_quality_loss()
        loss.backward()
        for encoder in (model.real_encoder, model.generated_encoder):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in encoder.parameters()), 0.)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in generator.denoiser.parameters() if p.grad is not None), 0.)
        optimizer = build_optimizer(model, optimizer_config())
        ids = [id(p) for g in optimizer.param_groups for p in g['params']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters() if p.requires_grad})
        old = model.generated_encoder[0].weight.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(old, model.generated_encoder[0].weight))

    def test_empty_and_measured_only_batches_connect_both_encoders(self):
        for mode in ('direct', 'learned'):
            for empty in (False, True):
                batch = data()
                model = make_reader(ospe_config=dict(EMBEDDING_MODE=mode), quality=True).train()
                points = batch['points'][:, 1:]
                if empty: points = points[:0]
                features, _ = model.encode_pillars([points], [None], batch)
                (features.sum() + model.get_semantic_loss() + model.get_quality_loss()).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_generated_only_batch_connects_empty_real_encoder_and_ospe(self):
        from test_source_aware_pillars import frame
        from test_s1_quality_training import with_targets
        points, meta = frame()
        meta = with_targets(meta)
        model = make_reader(quality=True).train()
        features, _ = model.encode_pillars([points[2:]], [meta], data())
        (features.sum() + model.get_semantic_loss() + model.get_quality_loss()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_new_config_contract_declares_only_encoder_and_ospe_changes(self):
        from easydict import EasyDict
        from pcdet.config import cfg_from_yaml_file
        from test_online_semantic_point_encoding import ROOT, assert_backend_matches
        for filename in ('hgsfusion_vod_ospe.yaml','hgsfusion_vod_ospe_learned.yaml'):
            cfg = cfg_from_yaml_file(str(ROOT/'tools/cfgs/hgsfusion'/filename), EasyDict())
            contract = assert_backend_matches(cfg)
            self.assertEqual(contract['ospe_declared_reader_changes'],{
                'MODEL.FusionVFE.RadarBackbone.READER.SHARED_POINT_ENCODER':dict(recorded=True,current=False)})
            self.assertEqual(contract['ospe_point_encoder_input_dims'],dict(measured=31,generated=31,quality=29))
            self.assertEqual(contract['ospe_measured_validity_slot'],28)
            self.assertFalse(cfg.MODEL.FusionVFE.RadarBackbone.READER.SHARED_POINT_ENCODER)
            cfg.MODEL.FusionVFE.RadarBackbone.READER.GENERATED_POOLING = 'weighted_mean'
            with self.assertRaisesRegex(AssertionError,'more than'):assert_backend_matches(cfg)


if __name__ == '__main__':
    unittest.main()
