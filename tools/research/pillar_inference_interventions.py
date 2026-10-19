"""Evaluation-only interventions on a trained source-aware pillar reader.

No parameters or training forwards are changed. Late fusion still receives the
original generated points/metadata in every mode.
"""

import torch


def real_pillar_mask(reader, points_list, indices):
    """Locate pillars containing valid measured points in a sorted union grid."""
    height, width = reader.spatial_shape
    indices = indices.long()
    union = (indices[:, 0] * height + indices[:, 1]) * width + indices[:, 2]
    measured = []
    for batch, points in enumerate(points_list):
        xyz = points[points[:, -2] > 0.5, :3]
        valid = (torch.isfinite(xyz).all(1) & (xyz >= reader.pc_range[:3]).all(1) &
                 (xyz < reader.pc_range[3:]).all(1))
        xy = reader._xy_indices(xyz[valid])
        measured.append((batch * height + xy[:, 1]) * width + xy[:, 0])
    measured = torch.cat(measured).unique()
    positions = torch.searchsorted(union, measured)
    if len(positions) and (bool((positions >= len(union)).any()) or
                           not torch.equal(union[positions], measured)):
        raise AssertionError('Measured pillar absent from source-aware union')
    mask = torch.zeros(len(indices), dtype=torch.bool, device=indices.device)
    mask[positions] = True
    return mask


class PillarInferenceInterventions:
    def __init__(self, reader):
        self.reader = reader
        self.original = reader.encode_pillars
        self.mode = 'baseline'
        self.last = {}
        reader.encode_pillars = self.encode_pillars

    def close(self):
        self.reader.encode_pillars = self.original

    def encode_pillars(self, points_list, groups):
        if self.reader.training:
            raise RuntimeError('Pillar interventions must only run in evaluation mode')
        if self.mode == 'A_real_only':
            # LayerNorm is per point: removing generated rows preserves the
            # measured encoder/max exactly, sets its generated residual to zero,
            # and removes generated-only sparse coordinates at the same time.
            measured = [points[points[:, -2] > 0.5] for points in points_list]
            features, indices = self.original(measured, [None] * len(measured))
            scale = 0.
            generated_only = 0
        else:
            if self.mode != 'baseline' and self.mode not in ('B_lambda_0.1', 'B_lambda_0.3', 'B_lambda_0.5'):
                raise ValueError(f'Unknown pillar intervention {self.mode}')
            features, indices = self.original(points_list, groups)
            measured = real_pillar_mask(self.reader, points_list, indices)
            generated_only = int((~measured).sum())
            if generated_only != self.reader.metrics['pillar_generated_only_cells']:
                raise AssertionError('Pure-generated pillar identification differs from reader')
            scale = 1. if self.mode == 'baseline' else float(self.mode.rsplit('_', 1)[1])
            if self.mode != 'baseline':
                factors = features.new_ones((len(features), 1))
                factors[~measured] = scale
                features = features * factors
        self.last = dict(self.reader.metrics,
                         intervention=self.mode, output_pillars=len(indices),
                         pure_generated_output_pillars=generated_only,
                         pure_generated_output_scale=scale)
        return features, indices
