import sys
from pathlib import Path
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/research'))
from xyz_pilot_core import (GeometryDenoiser, local_teacher, measured_split, physical_backtrack,
                            predict, project, ray_basis, select_queries)


class XYZPilotTests(unittest.TestCase):
    def inputs(self, n=4):
        prior = torch.tensor([[0., 0., 10.]]).repeat(n, 1)
        return dict(condition=torch.randn(n, 7), prior=prior,
            source=prior.clone(), baseline=prior.clone(), basis=ray_basis(prior),
            query_id=torch.arange(n), source_index=torch.arange(n) // 2,
            r2c=torch.eye(4), p2=torch.tensor([[100., 0., 50., 0.], [0., 100., 50., 0.], [0., 0., 1., 0.]]),
            image_shape=torch.tensor([100., 100.]), pc_range=torch.tensor([-4., -4., 0., 4., 4., 20.]),
            image_features=[torch.randn(4, 15, 15), torch.randn(4, 8, 8)])

    def test_local_basis_is_orthonormal_including_vertical_ray(self):
        basis = ray_basis(torch.tensor([[0., 0., 10.], [2., -3., 5.], [1., 0., 0.]]))
        torch.testing.assert_close(basis.transpose(1, 2) @ basis, torch.eye(3).expand(3, 3, 3), atol=1e-6, rtol=0)

    def test_same_pixel_measurements_are_not_rasterized_away(self):
        cloud = np.array([[0., 0., 10.], [0., 0., 10.1], [0., 0., 10.2]], np.float32)
        prior = np.array([[0., 0., 10.05]], np.float32)
        teacher = local_teacher(prior, prior, cloud, np.array([-1]), np.full(3, -1), support_count=8)
        self.assertTrue(teacher['valid'][0])
        self.assertEqual(int((teacher['mixture'] > 0).sum()), 3)

    def test_teacher_rejects_nearby_different_object_and_keeps_no_label_unknown(self):
        prior = np.array([[0., 0., 10.], [3., 0., 10.]], np.float32)
        cloud = np.array([[0., 0., 10.], [.2, 0., 10.], [.3, 0., 10.], [.4, 0., 10.]])
        teacher = local_teacher(prior, prior, cloud, np.array([1, 2]), np.array([2, 1, 1, 1]))
        self.assertTrue(teacher['valid'][0])
        self.assertFalse(teacher['valid'][1])
        self.assertFalse(bool((teacher['ids'][0] == 0).any()))
        self.assertEqual(float(teacher['weight'][1]), 0.)

    def test_reused_measured_support_has_bounded_expected_supervision_mass(self):
        cloud = np.array([[0., 0., 10.], [.1, 0., 10.], [.2, 0., 10.]], np.float32)
        prior = np.array([[0., 0., 10.]] * 12, np.float32)
        t = local_teacher(prior, prior, cloud, np.full(12, -1), np.full(3, -1))
        load = np.zeros(len(cloud))
        for ids, mixture, weight in zip(t['ids'], t['mixture'], t['weight']):
            use = mixture > 0
            np.add.at(load, ids[use].numpy(), mixture[use].numpy() * float(weight))
        self.assertLessEqual(float(load.max()), 1.000001)

    def test_holdout_partition_is_grouped_by_voxel_and_reproducible(self):
        points = np.array([[1.01, 2.01, 3.01], [1.02, 2.02, 3.02], [4., 5., 6.]])
        a, b = measured_split(points, 9), measured_split(points, 9)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a[0], a[1])

    def test_backtrack_preserves_all_queries_and_rejects_nonfinite_moves(self):
        inputs = self.inputs()
        proposed = inputs['prior'].clone()
        proposed[0] = float('nan')
        proposed[1, 0] = 100
        output, fraction = physical_backtrack(proposed, inputs)
        self.assertEqual(len(output), len(proposed))
        self.assertTrue(torch.isfinite(output).all())
        torch.testing.assert_close(output[0], inputs['prior'][0])
        self.assertEqual(float(fraction[0]), 0.)
        self.assertLessEqual(float((output - inputs['prior']).norm(dim=1).max()), 3.0001)
        self.assertLessEqual(float((output.norm(dim=1) - inputs['source'].norm(dim=1)).abs().max()), 2.0001)

    def test_cross_attention_and_state_receive_finite_gradients(self):
        torch.manual_seed(4)
        inputs = self.inputs()
        model = GeometryDenoiser(7, (4, 4), width=8)
        state = torch.randn(4, 3, requires_grad=True)
        model(state, torch.ones(4) * .3, inputs).square().mean().backward()
        self.assertTrue(torch.isfinite(state.grad).all())
        for parameter in (model.query.weight, model.key.weight, model.value.weight, model.image_projection[0].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.)

    def test_projection_changes_when_point_moves_across_original_ray(self):
        inputs = self.inputs()
        shifted = inputs['prior'].clone()
        shifted[:, 0] += .5
        old, _ = project(inputs['prior'], inputs)
        new, _ = project(shifted, inputs)
        torch.testing.assert_close(new[:, 0] - old[:, 0], torch.full((4,), 5.))

    def test_prediction_is_reproducible_and_does_not_consume_targets(self):
        torch.manual_seed(2)
        model = GeometryDenoiser(7, (4, 4), width=8).eval()
        inputs = self.inputs()
        a = predict(model, inputs, 'xyz_diffusion', seed=8, steps=3)[0]
        decorated = dict(inputs, teacher=torch.full((4, 3), float('nan')), gt_boxes='not an input')
        b = predict(model, decorated, 'xyz_diffusion', seed=8, steps=3)[0]
        torch.testing.assert_close(a, b)
        self.assertTrue(torch.isfinite(a).all())
        ray = predict(model, inputs, 'ray_diffusion', seed=8, steps=3)[0]
        torch.testing.assert_close(ray[:, :2], inputs['prior'][:, :2])

    def test_query_selection_preserves_identity_without_slicing_image_pyramid(self):
        inputs = self.inputs()
        subset = select_queries(inputs, torch.tensor([3, 1]))
        torch.testing.assert_close(subset['query_id'], torch.tensor([3, 1]))
        self.assertIs(subset['image_features'], inputs['image_features'])

    def test_ray_prediction_respects_connected_ray_segment(self):
        torch.manual_seed(8)
        model = GeometryDenoiser(7, (4, 4), width=8).eval()
        inputs = self.inputs()
        inputs['ray_limits'] = torch.tensor([[-.2, .3]]).repeat(4, 1)
        output = predict(model, inputs, 'ray_diffusion', seed=1, steps=3)[0]
        displacement = output[:, 2] - inputs['prior'][:, 2]
        self.assertGreaterEqual(float(displacement.min()), -.200001)
        self.assertLessEqual(float(displacement.max()), .300001)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
