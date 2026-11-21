"""Explicit trainable subsets for radar-query residual probes."""
import torch.nn as nn


ADAPTER = 'fusion_vfe.RadarVFE.reader.radar_query_visual_residual'
READER = 'fusion_vfe.RadarVFE.reader'


def configure_finetune(model, mode='none', keep_rsc_gate_state=False):
    if mode not in ('none', 'adapter', 'reader_head'):
        raise ValueError('Unknown radar-query finetune mode')
    model._rqvr_finetune_mode = mode
    model._keep_rsc_gate_state = bool(keep_rsc_gate_state or mode != 'none')
    prefixes = () if mode == 'none' else ((ADAPTER,) if mode == 'adapter' else (READER, 'dense_head'))
    model._rqvr_trainable_prefixes = prefixes
    if mode == 'none':
        return
    if not hasattr(model, '_rqvr_original_trainable'):
        model._rqvr_original_trainable = {name: p.requires_grad for name, p in model.named_parameters()}
    count = 0
    for name, parameter in model.named_parameters():
        selected = any(name == prefix or name.startswith(prefix + '.') for prefix in prefixes)
        enabled = model._rqvr_original_trainable[name] and selected
        parameter.requires_grad_(enabled)
        count += parameter.numel() if enabled else 0
    if count == 0:
        raise ValueError('Finetune mode selected no parameters; adapter mode requires an enabled radar-query module')
    enforce_finetune_state(model)


def enforce_finetune_state(model):
    """Keep frozen statistics fixed without disabling training-only loss branches."""
    if getattr(model, '_rqvr_finetune_mode', 'none') == 'none':
        return
    prefixes = model._rqvr_trainable_prefixes
    for name, module in model.named_modules():
        selected = any(name == prefix or name.startswith(prefix + '.') for prefix in prefixes)
        if not selected and isinstance(module, (nn.modules.batchnorm._BatchNorm,
                                                nn.modules.dropout._DropoutNd)):
            module.eval()
