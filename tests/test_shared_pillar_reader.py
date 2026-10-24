"""Shared encoding, measured foreground routing and reliability-weighted max."""
import copy
import unittest
import torch

from test_source_aware_pillars import Reader, frame, repeat_generated


def shared_reader(quality=True):
    torch.manual_seed(42)
    return Reader([32], .16, [0,-25.6,-3,51.2,25.6,2],
        quality_config={'ENABLED':quality}, shared_point_encoder=True,
        generated_pooling='weighted_max', include_foreground=True)


def foreground_frame():
    points, meta = frame()
    fg = points[:1].clone()
    fg[:, -2:] = 0
    fg[:, 7:15] = 0
    fg[:, 9] = 1
    points = torch.cat((points[:2], fg, points[2:]))
    meta.update(quality_direct_error=torch.tensor([.1,.8]),
        quality_direct_weight=torch.ones(2), quality_weak_error=torch.zeros(2),
        quality_weak_weight=torch.zeros(2), quality_weak_valid=torch.zeros(2,dtype=torch.bool),
        quality_weak_coefficient=0.)
    return points,meta


class SharedReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_one_shared_encoder_and_three_roles_have_aligned_features(self):
        model=shared_reader()
        points,meta=foreground_frame()
        # Raw semantic placeholders must never be interpreted as class evidence.
        points[:2,7:15]=1
        captured=[]
        handle=model.shared_encoder.register_forward_pre_hook(lambda m,a:captured.append(a[0].detach()))
        model.encode_pillars([points],[meta])
        handle.remove()
        self.assertEqual(len(captured),1)
        self.assertEqual(tuple(captured[0].shape),(5,31))
        self.assertFalse(hasattr(model,'real_encoder'))
        self.assertFalse(hasattr(model,'generated_encoder'))
        torch.testing.assert_close(captured[0][:2,19:27],torch.zeros(2,8))
        torch.testing.assert_close(captured[0][2,19:27],points[2,7:15])
        torch.testing.assert_close(captured[0][:,-2:],points[:,-2:])
        self.assertEqual(model.metrics['pillar_foreground_points'],1)
        self.assertEqual(model.metrics['pillar_real_points'],3)
        self.assertEqual(model.metrics['pillar_generated_points'],2)
        self.assertEqual(model.metrics['reader_quality_direct_count'],2)
        self.assertTrue(any(isinstance(m,torch.nn.LayerNorm) for m in model.shared_encoder.modules()))
        self.assertFalse(any(isinstance(m,torch.nn.BatchNorm1d) for m in model.shared_encoder.modules()))

    def test_foreground_semantics_change_pillar_features_without_generated_points(self):
        model=shared_reader().eval()
        points,_=foreground_frame()
        measured=points[:3]
        changed=measured.clone()
        changed[2,7:15]=0
        changed[2,10]=1
        first,indices=model.encode_pillars([measured],[None])
        second,other=model.encode_pillars([changed],[None])
        torch.testing.assert_close(indices,other)
        self.assertGreater(float((first-second).abs().sum()),0.)

    def test_generated_features_are_weighted_before_channelwise_max(self):
        model=shared_reader().eval()
        points,meta=foreground_frame()
        # Put both generated points in the same pillar, with different semantics.
        points[-1,:3]=points[-2,:3]+.01
        points[-2:,7:15]=0
        points[-2,7]=1
        points[-1,8]=1
        meta['mask_score']=torch.ones(2)
        meta['generated_xyz']=points[-2:,:3].clone()
        meta['offset_xyz']=meta['generated_xyz']-points[1,:3]
        prepared=model._frame_features(points,meta)
        generated=model.shared_encoder(model._shared_generated_input(prepared[3]))
        weights=.5*prepared[4]*prepared[5]  # initialized quality sigmoid=.5
        expected=(generated*weights[:,None]).amax(0)
        captured=[]
        handle=model.generated_projection.register_forward_pre_hook(lambda m,a:captured.append(a[0].detach()))
        _,indices=model.encode_pillars([points],[meta])
        handle.remove()
        xy=model._xy_indices(points[-1:,:3])[0]
        index=((indices[:,1]==xy[1])&(indices[:,2]==xy[0])).nonzero()[0,0]
        torch.testing.assert_close(captured[0][index],expected)
        # A mean would produce a different result when channel winners differ.
        self.assertGreater(float((expected-(generated*weights[:,None]).sum(0)).abs().sum()),0.)

    def test_quality_bce_and_detection_backpropagate_without_foreground_metadata_leak(self):
        model=shared_reader().train()
        points,meta=foreground_frame()
        points.requires_grad_()
        meta['generated_xyz']=points[-2:,:3]
        meta['offset_xyz']=points[-2:,:3]-points[1,:3]
        fused,_=model.encode_pillars([points],[meta])
        self.assertGreater(float(model.get_quality_loss()),0.)
        (fused.square().mean()+model.get_quality_loss()).backward()
        for module in [model.shared_encoder,model.reliability,model.pillar_gate,model.generated_projection]:
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()),0.)
        self.assertGreater(float(points.grad[-2:,:3].abs().sum()),0.)
        self.assertGreater(float(points.grad[2,7:15].abs().sum()),0.)

    def test_low_reliability_is_not_canceled_by_normalization(self):
        model=shared_reader().eval()
        points,meta=foreground_frame()
        high,_=model.encode_pillars([points],[meta])
        with torch.no_grad():
            model.reliability[-1].bias.fill_(-10)
        low,_=model.encode_pillars([points],[meta])
        # Last pillar contains generated points only.
        self.assertLess(float(low[-1].norm()),float(high[-1].norm())*.01)

    def test_empty_generated_quality_is_zero_and_foreground_is_measured(self):
        model=shared_reader().train()
        points,_=foreground_frame()
        output,_=model.encode_pillars([points[:3]],[None])
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(float(model.get_quality_loss()),0.)
        self.assertEqual(model.metrics['pillar_generated_points'],0)
        self.assertEqual(model.metrics['pillar_foreground_points'],1)
        model.get_quality_loss().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.reliability.parameters()))


if __name__=='__main__':
    unittest.main()
