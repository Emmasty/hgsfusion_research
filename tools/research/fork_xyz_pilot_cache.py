"""Reuse immutable XYZ pilot inputs for a new training seed, without re-encoding.

Copies the exact preparation manifest and shares the cache by a symlink.
No trained weights, training budget or predictions are copied. The train stage
records its independent --seed in training.json; the preparation seed stays as
originally recorded in manifest.json.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fork(source, output):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents:
        raise ValueError('Choose a destination outside the source pilot directory')
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['protocol'] != 'raw_xyz_geometry_v1':
        raise ValueError('Unexpected source protocol')
    for name, expected in manifest['source_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Cached protocol source changed: {name}')
    for split, frames in (('train', manifest['train_ids']), ('val', manifest['val_ids'])):
        for frame in frames:
            if not (source / f'cache/{split}_{frame}.pt').is_file():
                raise FileNotFoundError(f'Missing cache: {split}_{frame}')
    output.mkdir(parents=True, exist_ok=True)
    for name in ('manifest.json', 'coverage.json'):
        destination = output / name
        if destination.exists():
            if digest(destination) != digest(source / name):
                raise ValueError(f'Destination already contains a different {name}')
        else:
            destination.write_bytes((source / name).read_bytes())
    cache = output / 'cache'
    if cache.exists() or cache.is_symlink():
        if not cache.is_symlink() or cache.resolve() != (source / 'cache').resolve():
            raise ValueError('Destination cache points to a different protocol')
    else:
        cache.symlink_to(os.path.relpath(source / 'cache', output), target_is_directory=True)
    provenance = dict(source=str(source), source_manifest_sha256=digest(source / 'manifest.json'),
        preparation_seed=manifest['seed'], split_seed=manifest['split_seed'],
        shared_cache=True, copied_trained_weights=False,
        next_stage='train --seed NEW_SEED --output DESTINATION, then evaluate --output DESTINATION')
    (output / 'cache_origin.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return dict(output=str(output), train_frames=len(manifest['train_ids']),
                val_frames=len(manifest['val_ids']), **provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'output/test/1028/xyz_supervision_pilot')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/test/1029/xyz_supervision_seed1029')
    args = parser.parse_args()
    print(json.dumps(fork(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
