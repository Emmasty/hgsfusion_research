"""Check inference interventions before running full-val detector evaluation."""

import importlib.util
from pathlib import Path
import unittest

import torch

from test_source_aware_pillars import reader, frame


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('pillar_interventions_test', ROOT /
    'tools/research/pillar_inference_interventions.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PillarInterventionTests(unittest.TestCase):
    def test_A_equals_zero_gate_and_removal_of_generated_only_coordinates(self):
        model = reader().eval()
        points, meta = frame()
        captured = {}
        projection = model.generated_projection.register_forward_hook(
            lambda m, args, out: captured.update(projection=out.detach()))
        gate = model.pillar_gate.register_forward_hook(
            lambda m, args, out: captured.update(gate=out.sigmoid().detach()))
        full, full_indices = model.encode_pillars([points], [meta])
        projection.remove()
        gate.remove()
        measured = module.real_pillar_mask(model, [points], full_indices)
        expected = (full - captured['gate'] * captured['projection'])[measured]
        controller = module.PillarInferenceInterventions(model)
        controller.mode = 'A_real_only'
        actual, indices = model.encode_pillars([points], [meta])
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(indices, full_indices[measured])
        self.assertEqual(controller.last['pure_generated_output_pillars'], 0)
        self.assertEqual(controller.last['pillar_generated_points'], 0)
        controller.close()

    def test_B_only_scales_pure_generated_features_and_preserves_all_indices(self):
        model = reader().eval()
        points, meta = frame()
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        controller = module.PillarInferenceInterventions(model)
        original, original_indices = model.encode_pillars([points, points], [meta, meta])
        measured = module.real_pillar_mask(model, [points, points], original_indices)
        for scale in (0.1, 0.3, 0.5):
            controller.mode = f'B_lambda_{scale}'
            actual, indices = model.encode_pillars([points, points], [meta, meta])
            torch.testing.assert_close(indices, original_indices, rtol=0, atol=0)
            torch.testing.assert_close(actual[measured], original[measured], rtol=0, atol=0)
            torch.testing.assert_close(actual[~measured], original[~measured] * scale, rtol=0, atol=0)
        controller.close()
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)

    def test_empty_real_branch_and_train_guard(self):
        model = reader().eval()
        points, meta = frame()
        controller = module.PillarInferenceInterventions(model)
        original, indices = model.encode_pillars([points[2:]], [meta])
        controller.mode = 'B_lambda_0.3'
        actual, same_indices = model.encode_pillars([points[2:]], [meta])
        torch.testing.assert_close(actual, original * 0.3)
        torch.testing.assert_close(indices, same_indices)
        controller.mode = 'A_real_only'
        empty, empty_indices = model.encode_pillars([points[2:]], [meta])
        self.assertEqual(len(empty), 0)
        self.assertEqual(len(empty_indices), 0)
        model.train()
        with self.assertRaisesRegex(RuntimeError, 'evaluation'):
            model.encode_pillars([points], [meta])
        controller.close()


if __name__ == '__main__':
    unittest.main()
