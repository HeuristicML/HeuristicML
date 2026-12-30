"""Count trainable parameters on CPU in the pinned model and depth sensitivities."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / 'runs/diagnostics/earthformer'))
from joint import network
from train import model_for, sha
from earthformer.cuboid_transformer import cuboid_transformer as ct


def inventory(net):
    groups = defaultdict(int)
    tensors = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            raise ValueError('Unexpected frozen parameter')
        tokens = name.split('.')
        if tokens[0] in ('encoder', 'decoder'):
            depth = 3 if tokens[1] in ('blocks', 'self_blocks', 'cross_blocks') else 2
            key = '.'.join(tokens[:depth])
        else:
            key = tokens[0]
        groups[key] += p.numel()
        tensors[name] = list(p.shape)
    assert sum(groups.values()) == sum(p.numel() for p in net.parameters())
    return dict(total=sum(groups.values()), groups=dict(sorted(groups.items())),
                tensors=len(tensors), shapes_sha256=hashlib.sha256(
                    json.dumps(tensors, sort_keys=True).encode()).hexdigest())


def audit(config):
    # The historical wrapper checks both file hashes before construction.
    net, _ = model_for(config)
    joint_net, _ = network(config)
    data = dict(v1=inventory(net), joint=inventory(joint_net))
    assert data['v1']['total'] == 8659677 and data['joint']['total'] == 8659779
    a, b = (x['groups'].copy() for x in data.values())
    assert b.pop('dec_final_proj') - a.pop('dec_final_proj') == 102 and a == b
    cfg = yaml.safe_load(config.read_text())['model']
    cfg['block_units'] = None
    for key, new_key in [('self_pattern', 'enc_attn_patterns'),
                         ('cross_self_pattern', 'dec_self_attn_patterns'),
                         ('cross_pattern', 'dec_cross_attn_patterns')]:
        cfg[new_key] = [cfg.pop(key)] * len(cfg['enc_depth'])
    assert inventory(ct.CuboidTransformerModel(**cfg)) == data['v1']
    assert cfg['enc_depth'] == cfg['dec_depth'] == [1, 1]
    assert cfg['dec_use_first_self_attn'] is False
    # Table 9 repeats each scale twice and shows an initial decoder self-attention.
    cfg.update(enc_depth=[2, 2], dec_depth=[2, 2])
    data['depth2'] = inventory(ct.CuboidTransformerModel(**cfg))
    cfg.update(dec_use_first_self_attn=True)
    data['depth2_first_self'] = inventory(ct.CuboidTransformerModel(**cfg))
    return dict(config=sha(config), architecture=sha(ct.__file__), program=sha(Path(__file__)),
                counts=data)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--config', type=Path, required=True)
    print(json.dumps(audit(cli.parse_args().config), indent=2))
