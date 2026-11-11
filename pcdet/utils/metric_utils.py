"""Convert detached scalar diagnostics without one device transfer per value."""
from collections import defaultdict

import torch


def scalar_metrics_to_python(metrics):
    result = dict(metrics)
    groups = defaultdict(list)
    for name, value in metrics.items():
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(f'Diagnostic {name} must be scalar')
            groups[(value.device, value.dtype)].append((name, value.detach().reshape(())))
    for entries in groups.values():
        # Preserve dtype and Python int/float/bool types, including int64 counts.
        values = torch.stack([value for _, value in entries]).cpu().tolist()
        result.update((name, value) for (name, _), value in zip(entries, values))
    return result
