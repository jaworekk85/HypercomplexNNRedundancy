"""Fixed-site compression severity controls; reuse the frozen Hamilton compiler."""
import torch

from src.compression.component_reassembly import packing_indices
from src.compression.grouping_mechanism import raw, q_moments, regroup, physical_fit
from src.compression.resnet_reassembly import compile_block, original_quartets, local_mse
from src.models.cifar_resnet import CifarResNet20


def retained_units(features, fraction):
    width = features.shape[1] // 4
    count = round(width * fraction)
    if features.shape[1] != 4 * width or not 0 < fraction < 1:
        raise ValueError('Invalid quaternion features or fraction')
    if abs(count - width * fraction) > 1e-10 or count < 2:
        raise ValueError('Exact integer width of at least two units required')
    scores = features.double().square().mean((0, 2, 3)).reshape(4, width).sum(0)
    if not bool(torch.isfinite(scores).all()):
        raise ValueError('Nonfinite FIT unit energy')
    ranking = sorted(range(width), key=lambda i: (-float(scores[i]), i))
    return sorted(ranking[:count]), ranking


def assignments(features, fraction, seed, block, offset):
    kept, ranking = retained_units(features, fraction)
    width = features.shape[1] // 4
    base = seed + offset + block * 10000
    groups = {'original': regroup(kept, width, 'role', 0, base),
              'role_100_0': regroup(kept, width, 'role', 1, base),
              'free_100_0': regroup(kept, width, 'free', 1, base + 1000)}
    expected = sorted(packing_indices(groups['original'], width))
    for qs in groups.values():
        if sorted(packing_indices(qs, width)) != expected:
            raise AssertionError('Scalar retention differs across assignments')
    return {'kept_units': kept, 'fit_energy_ranking': ranking,
            'groups': {c: [list(q) for q in qs] for c, qs in groups.items()}}


def skeleton(baseline, blocks, fraction, device='cpu'):
    widths = [w for w in baseline['quaternion_widths'] for _ in range(3)]
    if len(set(blocks)) != len(blocks) or not blocks or min(blocks) < 0 or max(blocks) >= 9:
        raise ValueError('Invalid intervention sites')
    hidden = widths[:]
    for b in blocks:
        hidden[b] = round(widths[b] * fraction)
        if abs(hidden[b] - widths[b] * fraction) > 1e-10 or hidden[b] < 2:
            raise ValueError('Invalid retained hidden width')
    return CifarResNet20('quaternion', baseline['real_widths'],
                        baseline['quaternion_widths'], baseline['classes'], hidden).to(device).eval()


def load_compact(path, baseline, blocks, fraction, device):
    model = skeleton(baseline, blocks, fraction, device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)['model'])
    return model.eval()


def ridge_penalty(source, fit_pack, kept, alpha):
    ids = packing_indices([original_quartets(source.conv1.out_channels)[i] for i in kept],
                          source.conv1.out_channels)
    moments = raw(fit_pack['features'][:, ids], fit_pack['targets'])
    gram, _ = q_moments(moments, source.conv2.out_channels)
    penalty = alpha * float(gram.diag().mean())
    if not penalty > 0:
        raise ValueError('Degenerate ridge scale')
    return penalty


def fit_block(source, packs, quartets, penalty, device, batch, stop=lambda: None):
    block, description = compile_block(source, [tuple(q) for q in quartets])
    ids = packing_indices(quartets, source.conv1.out_channels)
    selected = {s: {**p, 'selected_features': p['features'][:, ids]} for s, p in packs.items()}
    fitted = physical_fit(block, selected, penalty, device, batch, stop)
    stop()
    check = local_mse(block, packs['check_calibration'], device, batch)
    if abs(check - fitted['check_mse']) > 1e-6 * max(1., fitted['check_mse']):
        raise AssertionError('Physical fit/replay mismatch')
    return block, {'description': description, 'fit': fitted, 'float32_check_mse': check}


def contrasts(rows, levels=('mild', 'strong')):
    lookup = {(r['level'], r['seed'], r['case']): r for r in rows}
    gaps, interactions = [], []
    for level, seed, case in sorted(lookup):
        if case == 'original' or (level, seed, 'original') not in lookup:
            continue
        original = lookup[level, seed, 'original']['snapshots']
        mixed = lookup[level, seed, case]['snapshots']
        if [s['epoch'] for s in original] != [s['epoch'] for s in mixed]:
            raise AssertionError('Unpaired snapshot epochs')
        values = []
        for a, b in zip(original, mixed):
            x, y = a['metrics']['validation'], b['metrics']['validation']
            values.append({'epoch': a['epoch'], 'accuracy_gap_pp': 100*(x['accuracy']-y['accuracy']),
                           'ce_mixed_minus_original': y['cross_entropy']-x['cross_entropy']})
        gaps.append({'level': level, 'seed': seed, 'case': case, 'trajectory': values})
    by_key = {(r['level'], r['seed'], r['case']): r for r in gaps}
    for seed in sorted({r['seed'] for r in rows}):
        for case in ('role_100_0', 'free_100_0'):
            if not all((level, seed, case) in by_key for level in levels):
                continue
            low, high = (by_key[level, seed, case]['trajectory'][-1] for level in levels)
            interactions.append({'seed': seed, 'case': case, 'epoch': high['epoch'],
                'accuracy_gap_interaction_pp': high['accuracy_gap_pp']-low['accuracy_gap_pp'],
                'ce_gap_interaction': high['ce_mixed_minus_original']-low['ce_mixed_minus_original']})
    return gaps, interactions
