"""Selectable current/all-sweep conditioning before the shared point encoder.

Only observed radar rows are queried. GT boxes supply a training-only weak
target for current-sweep points only; neither GT nor semantics enter diffusion.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class OnlineSemanticPointEncoding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image_channels = tuple(config.get('IMAGE_CHANNELS', [64] * 4))
        self.mode = config.get('EMBEDDING_MODE', 'direct')
        self.sweep_mode = config.get('SWEEP_MODE', 'current')
        self.foreground_only = config.get('FOREGROUND_ONLY', False)
        self.preserve_raw_max = config.get('PRESERVE_RAW_MAX', False)
        if not isinstance(self.preserve_raw_max, bool):
            raise ValueError('OSPE PRESERVE_RAW_MAX must be boolean')
        self.detach_image_features = config.get('DETACH_IMAGE_FEATURES', True)
        self.time_epsilon = float(config.get('CURRENT_TIME_EPS', 1e-6))
        self.ignore_margin = float(config.get('IGNORE_MARGIN_M', .2))
        self.background_range = float(config.get('BACKGROUND_MAX_RANGE_M', 30.))
        self.background_weight = float(config.get('BACKGROUND_WEIGHT', .1))
        weights = config.get('CLASS_WEIGHTS', [self.background_weight, 1., 1., 1.])
        if (not isinstance(weights, (list, tuple)) or len(weights) != 4 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                    not math.isfinite(v) or v <= 0 for v in weights)):
            raise ValueError('OSPE CLASS_WEIGHTS must contain four finite positive weights: BG, Car, Pedestrian, Cyclist')
        self.class_weights = tuple(float(v) for v in weights)
        self.loss_weight = float(config.get('LOSS_WEIGHT', .1))
        hidden = int(config.get('HIDDEN_CHANNELS', 32))
        if (self.mode not in ('direct', 'learned') or self.sweep_mode not in ('current', 'all') or
                not self.image_channels or
                min(self.image_channels) < 1 or hidden < 1 or
                not isinstance(self.detach_image_features, bool) or
                not isinstance(self.foreground_only, bool) or
                not all(math.isfinite(v) for v in (self.time_epsilon, self.ignore_margin,
                    self.background_range, self.background_weight, self.loss_weight)) or
                self.time_epsilon <= 0 or self.ignore_margin < 0 or self.background_range <= 0 or
                self.background_weight <= 0 or self.loss_weight <= 0):
            raise ValueError('Invalid OSPE configuration')
        self.background_weight = self.class_weights[0]
        # Preserve initialization of the existing Reader, backbone and detector.
        with torch.random.fork_rng(devices=[]):
            self.classifier = nn.Sequential(
                nn.Linear(10 + sum(self.image_channels), hidden), nn.SiLU(), nn.Linear(hidden, 4))
        if self.mode == 'learned':
            mapping = torch.zeros(4, 8)
            if self.foreground_only:
                mapping[1:, :3] = torch.eye(3)
            else:
                mapping[:, :4] = torch.eye(4)
            self.semantic_mapping = nn.Parameter(mapping)

    def zero_loss(self):
        # Empty/ignored ranks must still participate in DDP for every OSPE parameter.
        return sum(parameter.reshape(-1)[0] * 0 for parameter in self.parameters())

    def _predict(self, physical, visual):
        # Protect the linear logits as well as Softmax/embedding, not merely a
        # cast after a potentially overflowing FP16 matrix multiplication.
        # Reader already disables CUDA autocast; this also protects standalone use.
        with torch.autocast(device_type=physical.device.type, enabled=False):
            logits = self.classifier(torch.cat((physical.float(), visual.float()), 1)).float()
            probability = logits.softmax(1)
            if self.foreground_only:
                # Preserve four-way classification/CE, but inject only soft
                # foreground evidence. No threshold removes weak detections.
                foreground = probability[:, 1:]
                embedding = (F.pad(foreground, (0, 5)) if self.mode == 'direct'
                             else foreground @ self.semantic_mapping[1:].float())
            else:
                embedding = (F.pad(probability, (0, 4)) if self.mode == 'direct'
                             else probability @ self.semantic_mapping.float())
        return logits, probability, embedding

    def _sample(self, points, batch, batch_index):
        """Project queried sweeps into the current image, preserving row order."""
        maps = batch.get('features')
        if not isinstance(maps, (list, tuple)) or len(maps) != len(self.image_channels):
            raise ValueError('OSPE requires the configured reduced image feature maps')
        height, width = batch['images'].shape[-2:]
        valid_height, valid_width = map(int, batch['image_shape'][batch_index])
        if min(height, width, valid_height, valid_width) <= 1:
            raise ValueError('Invalid OSPE image size')
        # Measured coordinates are conditions, never semantic-loss regression outputs.
        homogeneous = torch.cat((points[:, :3].detach().float(),
                                 torch.ones_like(points[:, :1])), 1)
        original = homogeneous @ torch.linalg.inv(batch['lidar_aug_matrix'][batch_index].float()).T
        camera = original @ batch['trans_lidar_to_cam'][batch_index].float().T
        projected = camera @ batch['trans_cam_to_img'][batch_index].float().T
        uv = projected[:, :2] / projected[:, 2:3].clamp_min(1e-4)
        valid = (torch.isfinite(uv).all(1) & (camera[:, 2] > .1) &
                 (uv[:, 0] >= 0) & (uv[:, 0] <= valid_width - 1) &
                 (uv[:, 1] >= 0) & (uv[:, 1] <= valid_height - 1))
        uv = uv[valid]
        if 'flip_x' in batch and bool(batch['flip_x'][batch_index]):
            uv = torch.stack((valid_width - 1 - uv[:, 0], uv[:, 1]), 1)
        if not len(uv):
            return valid, points.new_empty((0, sum(self.image_channels)))
        grid = (2 * uv / uv.new_tensor([width - 1, height - 1]) - 1).reshape(1, -1, 1, 2)
        values = []
        for feature, channels in zip(maps, self.image_channels):
            if feature.shape[1] != channels:
                raise ValueError('OSPE IMAGE_CHANNELS must match ImageVFE features')
            feature = feature[batch_index:batch_index + 1]
            if self.detach_image_features:
                feature = feature.detach()
            sampled = F.grid_sample(feature.float(), grid, mode='bilinear',
                                    padding_mode='zeros', align_corners=True)
            values.append(sampled[0, :, :, 0].T)
        return valid, torch.cat(values, 1)

    @torch.no_grad()
    def _labels(self, xyz, boxes):
        """Augmented radar XYZ and augmented [x,y,z,dx,dy,dz,yaw,class] GT.

        Preserve in-box positives including the inner boundary. Only the outer
        shell is ignored. Different-class overlaps are ambiguous, not first-hit.
        """
        if boxes.ndim != 2 or boxes.shape[1] != 8:
            raise ValueError('OSPE labels require eight-column 3D GT boxes')
        boxes = boxes[torch.isfinite(boxes).all(1) & (boxes[:, 3:6] > 0).all(1)]
        labels = torch.full((len(xyz),), -1, dtype=torch.long, device=xyz.device)
        labels[xyz.norm(dim=1) <= self.background_range] = 0
        if not len(boxes):
            return labels
        if not bool(((boxes[:, 7] >= 1) & (boxes[:, 7] <= 3) &
                     (boxes[:, 7] == boxes[:, 7].round())).all()):
            raise ValueError('OSPE GT classes must be Car=1, Pedestrian=2, Cyclist=3')
        delta = xyz[:, None] - boxes[None, :, :3]
        c, s = boxes[:, 6].cos(), boxes[:, 6].sin()
        local = torch.stack((delta[..., 0] * c + delta[..., 1] * s,
                             -delta[..., 0] * s + delta[..., 1] * c, delta[..., 2]), -1)
        half = boxes[:, 3:6] / 2
        inside = (local.abs() <= half).all(-1)
        shell = (local.abs() <= half + self.ignore_margin).all(-1).any(1)
        labels[shell] = -1
        hits = torch.stack([(inside & (boxes[None, :, 7] == cls)).any(1)
                            for cls in (1, 2, 3)], 1)
        unique = hits.sum(1) == 1
        labels[unique] = hits[unique].long().argmax(1) + 1
        return labels

    def forward(self, inputs, points, batch, batch_index):
        """Map aligned measured [N,31]/[N,17] to conditioned [N,31]."""
        if inputs.shape != (len(points), 31) or points.shape[1] != 17:
            raise ValueError('Misaligned OSPE measured inputs')
        zero = inputs.new_zeros(())
        metrics = {name: zero.clone() for name in (
            'current_points', 'history_points', 'query_points', 'valid_points',
            'current_valid_points', 'history_valid_points', 'supervised_points', 'correct_points',
            'background_points', 'foreground_predictions', 'semantic_norm_sum',
            'car_points', 'pedestrian_points', 'cyclist_points',
            'car_correct', 'pedestrian_correct', 'cyclist_correct')}
        loss = self.zero_loss()
        raw = (points[:, -2] > .5) & torch.isfinite(points[:, 6])
        current = raw & (points[:, 6].abs() < self.time_epsilon)
        query = (raw if self.sweep_mode == 'all' else current).nonzero(as_tuple=True)[0]
        metrics['current_points'] = current.sum()
        metrics['history_points'] = (raw & ~current).sum()
        metrics['query_points'] = zero + len(query)
        if not len(query):
            return inputs, loss, metrics
        valid, visual = self._sample(points[query], batch, batch_index)
        index = query[valid]
        metrics['valid_points'] = zero + len(index)
        metrics['current_valid_points'] = current[index].sum()
        metrics['history_valid_points'] = (~current[index]).sum()
        if not len(index):
            return inputs, loss, metrics
        # XYZ3, attributes4, pillar offsets3; no dependence on shared-encoder weights.
        physical = torch.cat((inputs[index, :3], inputs[index, 12:16], inputs[index, 3:6]), 1).detach()
        logits, probability, embedding = self._predict(physical, visual)
        predicted = probability.argmax(1)
        semantic = inputs[:, 19:27].index_copy(0, index, embedding.clamp(-5, 5))
        foreground = inputs[:, 27:28].index_copy(0, index, (predicted != 0).to(inputs.dtype)[:, None])
        tail = inputs[:, 28:]
        if self.foreground_only:
            # Slot 28 was unused for measured points. Keep query validity
            # separate from foreground existence (27) and provenance (29:31).
            valid_query = inputs[:, 28:29].index_copy(0, index, inputs.new_ones((len(index), 1)))
            tail = torch.cat((valid_query, inputs[:, 29:]), 1)
        output = torch.cat((inputs[:, :19], semantic, foreground, tail), 1)
        if self.training:
            # Injection scope is independent from GT supervision scope. Historical
            # moving returns must never be labelled by the current frame's boxes.
            labels = torch.full((len(index),), -1, device=points.device, dtype=torch.long)
            current_index = current[index]
            if bool(current_index.any()):
                if 'gt_boxes' not in batch:
                    raise ValueError('Training OSPE requires augmented 3D GT boxes')
                labels[current_index] = self._labels(
                    points[index[current_index], :3].detach(), batch['gt_boxes'][batch_index].detach())
            supervised = labels >= 0
            selected = labels[supervised]
            if len(selected):
                with torch.autocast(device_type=logits.device.type, enabled=False):
                    weights = logits.new_tensor(self.class_weights)[selected]
                    ce = F.cross_entropy(logits[supervised].float(), selected, reduction='none')
                    loss = loss + self.loss_weight * (ce * weights).sum() / weights.sum()
            with torch.no_grad():
                metrics['supervised_points'] = supervised.sum()
                metrics['correct_points'] = (predicted[supervised] == selected).sum()
                metrics['background_points'] = (selected == 0).sum()
                for cls, name in enumerate(('car', 'pedestrian', 'cyclist'), 1):
                    metrics[name + '_points'] = (selected == cls).sum()
                    metrics[name + '_correct'] = ((selected == cls) &
                                                  (predicted[supervised] == cls)).sum()
        metrics['foreground_predictions'] = (predicted != 0).sum()
        metrics['semantic_norm_sum'] = embedding.detach().norm(dim=1).sum()
        return output, loss, metrics
