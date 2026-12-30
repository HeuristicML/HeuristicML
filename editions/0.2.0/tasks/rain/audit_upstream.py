"""Optional one-time scientific audit. Run separately from the participant and judge."""
import argparse
import importlib
from pathlib import Path
import sys

import numpy as np

from score import score


def check(root, pred, source):
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(source.resolve()))
    sevir = importlib.import_module('earthformer.metrics.sevir')
    reference = sevir.SEVIRSkillScore(layout='NTHW', mode='0', metrics_list=('csi',))
    for path in sorted(pred.glob('*.npy')):
        # Match SEVIRDataLoader.process_data_dict, including float32 multiplication.
        def batch(file):
            return torch.from_numpy(np.load(file, allow_pickle=False))[None].float() * (1/255)
        reference.update(batch(path), batch(root / 'private' / path.name))
    upstream = reference.compute()
    ours, _ = score(root, pred)
    print('Sequences:', ours['n'], 'Official:', upstream['avg']['csi'], 'Local:', ours['score'])
    for key, estimate in ours['csi'].items():
        np.testing.assert_allclose(estimate, upstream[int(key)]['csi'], atol=2e-6, rtol=0)
    np.testing.assert_allclose(ours['score'], upstream['avg']['csi'], atol=2e-6, rtol=0)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--pred', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True, help='Earthformer checkout src/ directory')
    args = p.parse_args()
    check(args.root, args.pred, args.source)
