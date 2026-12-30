"""Offline integrity and test-frame overlap checks for a prepared SEVIR fold."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from prepare import windows


def audit(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    observed = set()
    hidden = set()
    n_hidden = 0
    shared_maxima = []
    seen_ids = set()
    expected_names = set()
    sequence_counts = {}
    for split in ('train', 'dev', 'test'):
        records = manifest['splits'][split]
        names = {r['name'] for r in records}
        ids = {r['id'] for r in records}
        if not names or len(names) != len(records) or names & expected_names or ids & seen_ids:
            raise ValueError('split overlap or duplicate names')
        seen_ids.update(ids)
        expected_names.update(names)
        expected = {(event_id, start) for event_id in ids for start in
                    windows(split, event_id, manifest['fold'], manifest['scale'])}
        if expected != {(r['id'], r['start']) for r in records} or len(expected) != len(records):
            raise ValueError(f'incorrect event-window assignment: {split}')
        sequences = root / split
        targets = root / 'private' if split == 'test' else sequences / 'target'
        dirs = {'input'} if split == 'test' else {'input', 'target'}
        if {p.name for p in sequences.iterdir()} != dirs:
            raise ValueError(f'unexpected directory contents: {split}')
        for directory, length in [(sequences / 'input', 13), (targets, 12)]:
            if directory.is_symlink() or {p.name for p in directory.iterdir()} != names:
                raise ValueError(f'file list differs from manifest: {directory}')
            private = split == 'test' and length == 12
            for name in names:
                path = directory / name
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f'expected ordinary array: {path}')
                raw = np.load(path, allow_pickle=False)
                if raw.shape != (length, 384, 384) or raw.dtype != np.uint8:
                    raise ValueError(f'invalid array: {path}')
                for frame in raw:
                    key = sha256(frame.tobytes()).digest()
                    if private:
                        n_hidden += 1
                        hidden.add(key)
                        if key in observed:
                            shared_maxima.append(int(frame.max()))
                    else:
                        observed.add(key)
        sequence_counts[split] = len(records)
    # Repeated native scans, if any, deserve inspection rather than silent removal.
    return dict(sequences=sequence_counts, private_frames=n_hidden,
                distinct_private_frames=len(hidden),
                shared_frame_hashes=len(observed & hidden),
                shared_private_frames=len(shared_maxima),
                shared_frames_at_or_above_16=sum(v >= 16 for v in shared_maxima))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    print(json.dumps(audit(p.parse_args().root), indent=2))
