"""Original detector contract, foreground routing, and absence of RHGM virtual leakage."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
import sys

import numpy as np
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/research'))
from check_diffusion_hgsfusion_backend import CONFIG, SHARED_CONFIG, ROOT, assert_backend_matches


def online_input_method():
    tree = ast.parse((ROOT/'pcdet/datasets/kitti/vod_dataset.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'VODDataset')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_online_input_points')
    scope = {'np':np}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'<dataset online input>','exec'),scope)
    return scope['get_online_input_points']


class BackendTests(unittest.TestCase):
    def test_shared_reader_is_an_explicit_exception_and_other_backend_is_original(self):
        cfg=cfg_from_yaml_file(str(SHARED_CONFIG),EasyDict())
        result=assert_backend_matches(cfg)
        self.assertFalse(result['original_model_config_equal'])
        self.assertTrue(result['original_backend_except_reader_config_equal'])
        self.assertTrue(result['original_backend_except_reader_and_image_depth_config_equal'])
        self.assertFalse(result['image_depth_supervision'])
        self.assertTrue(result['reader_quality_loss'])
        # Historical image-depth runs remain a supported, explicit exception.
        depth_cfg = copy.deepcopy(cfg)
        image = depth_cfg.MODEL.FusionVFE.ImageVFE
        image.USE_DEPTH = True
        image.FFN.update(DEPTH_TARGET_SOURCE='diffusion_depth_map', DEFER_FRUSTUM=True)
        image.FFN.LOSS.ARGS.sparse_valid_only = True
        image.F2V.update(FACTORIZED_DEPTH=True, DEPTH_CHANNEL_CHUNK=16, IMAGE_FLIP_AWARE=True)
        depth_result = assert_backend_matches(depth_cfg)
        self.assertFalse(depth_result['original_backend_except_reader_config_equal'])
        self.assertTrue(depth_result['image_depth_supervision'])
        cfg.MODEL.FUSION_AFTER_BEV.NAME='FusionAfterBEVAnchorGroups'
        with self.assertRaises(AssertionError):
            assert_backend_matches(cfg)

    def test_backend_matches_and_accidental_architecture_changes_fail(self):
        cfg = cfg_from_yaml_file(str(CONFIG),EasyDict())
        self.assertTrue(assert_backend_matches(cfg)['original_model_config_equal'])
        for mutate in [lambda c:c.MODEL.FusionVFE.RadarOccupancy.update(USE_OCC_LOSS=False),
                       lambda c:c.MODEL.FUSION_AFTER_BEV.update(NAME='FusionAfterBEVAnchorGroups'),
                       lambda c:c.MODEL.FusionVFE.RadarBackbone.READER.update(ENCODING_TYPE='source_aware'),
                       lambda c:c.MODEL.FusionVFE.OnlineDiffusion.update(STEPS_TRAIN=8)]:
            changed=copy.deepcopy(cfg)
            mutate(changed)
            with self.assertRaises(AssertionError):
                assert_backend_matches(changed)

    def test_original_measured_semantic_copies_and_never_cached_virtual_points(self):
        raw=np.arange(21,dtype=np.float64).reshape(3,7)
        foreground=np.concatenate([raw[[1]],np.eye(8)[[2]]],axis=1).astype(np.float32)
        cached_virtual=np.full((100,15),9999.,dtype=np.float32)
        fake=SimpleNamespace(dataset_cfg={'ONLINE_FOREGROUND_FROM_RHGM':True},no_dup=False,
            get_lidar=lambda idx:raw,get_virtual_point=lambda idx:(cached_virtual,foreground))
        actual=online_input_method()(fake,'00001')
        expected=np.ones((4,17))
        expected[:3,:7]=raw
        expected[3:,:15]=foreground
        expected[3:,-2:]=0
        np.testing.assert_array_equal(actual,expected)
        self.assertFalse(np.any(actual==9999.))
        self.assertEqual(np.sum(actual[:,-2]>.5),3)  # semantic copies cannot become diffusion anchors

    def test_legacy_online_input_unchanged_and_empty_foreground(self):
        raw=np.arange(14,dtype=np.float64).reshape(2,7)
        fake=SimpleNamespace(dataset_cfg={},get_lidar=lambda idx:raw)
        expected=np.ones((2,17),dtype=np.float32)
        expected[:,:7]=raw
        np.testing.assert_array_equal(online_input_method()(fake,'0'),expected)
        fake.dataset_cfg={'ONLINE_FOREGROUND_FROM_RHGM':True}
        fake.no_dup=False
        fake.get_virtual_point=lambda idx:(np.ones((20,15)),np.empty((0,15)))
        np.testing.assert_array_equal(online_input_method()(fake,'0'),expected.astype(np.float64))
        fake.no_dup=True
        with self.assertRaises(ValueError):
            online_input_method()(fake,'0')


if __name__=='__main__':
    unittest.main()
