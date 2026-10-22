import importlib.util
from pathlib import Path
import sys
import unittest
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('tangent_core_test',ROOT/'tools/research/tangent_pilot_core.py')
core=importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


class TangentPilotTests(unittest.TestCase):
    def test_basis_handles_parallel_up_and_normal_sign(self):
        normal=torch.tensor([[0.,1.,0.],[0.,-1.,0.],[0.,0.,-1.],[0.,0.,0.],[1.,2.,3.]])
        n,t=core.tangent_basis(normal)
        self.assertTrue(torch.isfinite(t).all())
        torch.testing.assert_close((t*n[:,:,None]).sum(1),torch.zeros(5,2),atol=1e-6,rtol=0)
        torch.testing.assert_close(t.transpose(1,2)@t,torch.eye(2).expand(5,2,2),atol=1e-6,rtol=0)

    def inputs(self):
        base=torch.tensor([[0.,0.,10.],[.1,0.,10.]])
        return dict(features=torch.randn(2,9),base_camera=base.clone(),base_radar=base.clone(),
            prior_radar=base.clone(),source_radar=base.clone(),r2c=torch.eye(4),
            p2=torch.tensor([[100.,0.,50.,0.],[0.,100.,50.,0.],[0.,0.,1.,0.]]),
            image_shape=torch.tensor([100,100]),pc_range=torch.tensor([-2.,-2.,0.,2.,2.,20.]))

    def test_zero_initialized_deterministic_is_exact_baseline(self):
        inputs=self.inputs();plane=core.PlaneHead(9);model=core.TangentHead(9)
        camera,radar,_=core.predict(inputs,plane,model,'deterministic')
        torch.testing.assert_close(camera,inputs['base_camera'])
        torch.testing.assert_close(radar,inputs['base_radar'])

    def test_invalid_move_never_drops_or_corrupts_query(self):
        inputs=self.inputs();bad=inputs['base_camera'].clone();bad[0]=float('nan');bad[1,0]=100
        camera,radar,accepted=core.physical_backtrack(bad,inputs)
        self.assertEqual(len(radar),2)
        self.assertTrue(torch.isfinite(radar).all())
        torch.testing.assert_close(radar[0],inputs['base_radar'][0])
        self.assertFalse(accepted[0])
        self.assertLessEqual(float((radar-inputs['prior_radar']).norm(dim=1).max()),3.0001)
        self.assertTrue((radar<inputs['pc_range'][3:]).all())

    def test_repeated_sampling_is_reproducible_and_bounded(self):
        model=core.TangentHead(9);features=torch.randn(12,9)
        a=core.sample_tangent(model,features,seed=1)
        b=core.sample_tangent(model,features,seed=1)
        c=core.sample_tangent(model,features,seed=2)
        torch.testing.assert_close(a,b)
        self.assertFalse(torch.equal(a,c))
        self.assertLessEqual(float(a.norm(dim=1).max()),.500001)

    def test_prediction_has_no_target_argument(self):
        import inspect
        self.assertNotIn('targets',inspect.signature(core.predict).parameters)
        inputs=self.inputs();plane=core.PlaneHead(9);model=core.TangentHead(9)
        baseline=core.predict(inputs,plane,model,'diffusion',seed=7)[0]
        # Adding arbitrary privileged data cannot change model predictions.
        decorated=dict(inputs,targets=torch.full((2,9),float('nan')))
        actual=core.predict(decorated,plane,model,'diffusion',seed=7)[0]
        torch.testing.assert_close(actual,baseline)


if __name__=='__main__':unittest.main()
