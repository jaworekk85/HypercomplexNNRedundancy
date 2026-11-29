"""Post hoc CPU analysis of saved CIFAR logits; no model loading or forward pass.

Temperature scaling (Guo2017Calibration) fits ONE positive temperature on the
500 CHECK labels, then evaluates on the separate, previously explored validation
split. This is a diagnostic, not a new compression method or test assessment.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/'results/cifar_grouping_severity'
OUTPUT = STUDY/'logit_analysis'
CASES = ('original', 'role_100_0', 'free_100_0')
PARTS = ('both_correct', 'both_wrong', 'lost', 'gained')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def per_image(logits, labels, temperature=1.):
    z, y = logits.double(), labels.long()
    if not temperature > 0 or not np.isfinite(temperature):
        raise ValueError('Temperature must be finite and positive')
    if z.ndim != 2 or y.shape != (len(z),) or not bool(torch.isfinite(z).all()):
        raise ValueError('Invalid logits/labels')
    lp = (z/temperature).log_softmax(1)
    prob = lp.exp()
    conf, pred = prob.max(1)
    ptrue = prob[torch.arange(len(y)), y]
    return {'nll': -lp[torch.arange(len(y)), y], 'correct': pred == y,
            'prediction': pred, 'confidence': conf, 'ptrue': ptrue,
            'brier': prob.square().sum(1)-2*ptrue+1}


def metrics(values):
    ok, loss = values['correct'], values['nll']
    def conditional(v, mask):
        return float(v[mask].mean()) if bool(mask.any()) else None
    ece = 0.
    conf = values['confidence']
    # Fifteen fixed equal-width bins; small-sample descriptive diagnostic only.
    bins = torch.clamp((conf*15).long(), max=14)
    for b in range(15):
        mask = bins == b
        if bool(mask.any()):
            ece += float(mask.double().mean())*abs(float(ok[mask].double().mean()-conf[mask].mean()))
    return {'n': len(loss), 'accuracy': float(ok.double().mean()), 'ce': float(loss.mean()),
            'wrong': int((~ok).sum()), 'mean_nll_correct': conditional(loss, ok),
            'mean_nll_wrong': conditional(loss, ~ok), 'mean_confidence': float(conf.mean()),
            'mean_confidence_wrong': conditional(conf, ~ok), 'brier': float(values['brier'].mean()),
            'ece_15': ece, 'ce_from_correct': float(loss[ok].sum()/len(loss)),
            'ce_from_wrong': float(loss[~ok].sum()/len(loss)),
            'wrong_confidence_ge_90': int(((~ok) & (conf >= .9)).sum()),
            'wrong_confidence_ge_99': int(((~ok) & (conf >= .99)).sum())}


def fit_temperature(logits, labels):
    """Convex NLL in inverse temperature beta, solved by derivative bisection."""
    z, y = logits.double(), labels.long()
    target = z[torch.arange(len(y)), y]
    def derivative(beta):
        return float(((z*torch.softmax(z*beta, 1)).sum(1)-target).mean())
    low, high = 1e-4, 1e4
    dlow, dhigh = derivative(low), derivative(high)
    boundary = None
    if dlow >= 0:
        beta, boundary = low, 'maximum_temperature'
    elif dhigh <= 0:
        beta, boundary = high, 'minimum_temperature'
    else:
        for _ in range(80):
            middle = (low+high)/2
            if derivative(middle) > 0:
                high = middle
            else:
                low = middle
        beta = (low+high)/2
    temperature = 1/beta
    before = metrics(per_image(z, y))['ce']
    after = metrics(per_image(z, y, temperature))['ce']
    if after > before+1e-10:
        raise AssertionError('CHECK temperature fit increased CHECK NLL')
    return {'temperature': temperature, 'fit_split': 'check_calibration',
            'fit_n': len(y), 'fit_ce_before': before, 'fit_ce_after': after,
            'boundary': boundary, 'inverse_temperature_bounds': [1e-4, 1e4]}


def pair_parts(reference, other):
    a, b = reference['correct'], other['correct']
    delta = other['nll']-reference['nll']
    masks = (a & b, ~a & ~b, a & ~b, ~a & b)
    parts = {name: {'n': int(mask.sum()), 'ce_contribution': float(delta[mask].sum()/len(delta))}
             for name, mask in zip(PARTS, masks)}
    if abs(sum(p['ce_contribution'] for p in parts.values())-float(delta.mean())) > 1e-12:
        raise AssertionError('CE decomposition failed')
    return parts


def tail(delta):
    positive = torch.sort(delta[delta > 0], descending=True).values
    return {'net_ce': float(delta.mean()), 'gross_positive_ce': float(positive.sum()/len(delta)),
            'gross_negative_ce': float(delta[delta < 0].sum()/len(delta)),
            'top_positive_contributions': {str(k): float(positive[:k].sum()/len(delta)) for k in (1, 5, 10, 50)},
            'note': 'Top-positive contributions use the full image-count denominator; cancellation can make them exceed the net.'}


def plot_analysis(pairs, interactions, means):
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    colors = {'raw': '#b45525', 'scaled': '#26798e'}
    for mode in ('raw', 'scaled'):
        rows = [r for r in pairs if r['split']=='validation' and r['case']=='free_100_0' and r['mode']==mode]
        y = [sum(r['ce_gap'] for r in rows if r['level']==level)/3 for level in ('mild', 'strong')]
        axes[0].plot([14.05, 42.15], y, '-o', color=colors[mode], label=mode)
        for seed in (2026, 2027, 2028):
            values = [next(r['ce_gap'] for r in rows if r['seed']==seed and r['level']==level) for level in ('mild', 'strong')]
            axes[0].plot([14.05, 42.15], values, color=colors[mode], alpha=.22, lw=.8)
    axes[0].set(title='Role-free CE gap', xlabel='Whole-model parameter saving (%)', ylabel='Mixed minus intact NLL')
    axes[0].legend(frameon=False)
    part_colors = ['#5681a4', '#c67539', '#75a46b', '#946eaa']
    for x, mode in enumerate(('raw', 'scaled')):
        row = next(r for r in means if r['split']=='validation' and r['case']=='free_100_0' and r['mode']==mode)
        positive = negative = 0.
        for part, color in zip(PARTS, part_colors):
            value = row['partition_difference'][part]
            base = positive if value>=0 else negative
            axes[1].bar(x, value, bottom=base, color=color, label=part.replace('_', ' ') if x==0 else None)
            if value>=0: positive += value
            else: negative += value
        axes[1].plot(x, row['ce_gap_interaction'], 'ko', ms=4)
    axes[1].set(title='Mean severity interaction: decomposition', ylabel='Strong gap minus mild gap (NLL)', xticks=[0, 1], xticklabels=['raw', 'scaled'])
    axes[1].legend(frameon=False, fontsize=7, loc='upper right')
    for seed, color in zip((2026, 2027, 2028), ('#5681a4', '#c67539', '#75a46b')):
        values = [next(r['ce_gap_interaction'] for r in interactions if r['split']=='validation' and r['case']=='free_100_0' and r['mode']==mode and r['seed']==seed) for mode in ('raw', 'scaled')]
        axes[2].plot([0, 1], values, '-o', color=color, label=str(seed))
    axes[2].set(title='All three source seeds', ylabel='Strong gap minus mild gap (NLL)', xticks=[0, 1], xticklabels=['raw', 'scaled'])
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.axhline(0, color='.4', lw=.6, ls='--')
        ax.grid(alpha=.15)
    fig.suptitle('Saved epoch-30 CIFAR logits; temperature fit on CHECK, evaluated on explored validation', fontsize=10)
    fig.tight_layout()
    pdf = OUTPUT/'confidence_diagnostics.pdf'
    fig.savefig(pdf, metadata={'CreationDate': None, 'ModDate': None})
    preview = ROOT/'.cache/severity_logit_analysis_preview.png'
    fig.savefig(preview, dpi=140)
    plt.close(fig)
    return {pdf.relative_to(ROOT).as_posix(): sha(pdf)}


def main():
    torch.set_num_threads(2)
    summary = json.loads((STUDY/'summary.json').read_text())
    if summary['status'] != 'completed' or len(summary['results']) != 18:
        raise ValueError('Expected all18completed models')
    sources = {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in
               [STUDY/'summary.json', STUDY/'protocol.json', STUDY/'completion_audit.json',
                ROOT/'scripts/analyze_severity_logits.py', ROOT/'tests_torch/test_severity_logit_analysis.py',
                ROOT/'docs/literature/exports/2026-11-29/calibration/guo17a.pmlr.bib',
                ROOT/'docs/literature/exports/2026-11-29/calibration/verification.json']}
    models, arrays, label_reference = [], {}, {}
    split_path = ROOT/'results/cifar_cnn/split_indices.npz'
    sources[split_path.relative_to(ROOT).as_posix()] = sha(split_path)
    with np.load(split_path) as split:
        validation_ids = split['validation'].tolist()
        check_ids = split['calibration'][1::2].tolist()
        train_ids = split['train'].tolist()
    if len(validation_ids)!=1000 or len(check_ids)!=500 or set(validation_ids) & set(check_ids):
        raise ValueError('Temperature-fitting/evaluation image overlap or unexpected split sizes')
    if set(check_ids) & set(train_ids):
        raise ValueError('Temperature-fitting images overlap supervised TRAIN')
    for row in summary['results']:
        key = (row['seed'], row['level'], row['case'])
        folder = STUDY/f'seed_{key[0]}'/'models'/key[1]/key[2]/'epoch_030'
        record = json.loads((folder/'result.json').read_text())
        path = folder/'logits.pt'
        if sha(path) != record['artifacts']['logits.pt']:
            raise ValueError('Saved logits changed: '+str(path))
        for p in (path, folder/'result.json'):
            sources[p.relative_to(ROOT).as_posix()] = sha(p)
        payload = torch.load(path, map_location='cpu', weights_only=True)
        fit = fit_temperature(payload['logits']['check_calibration'], payload['labels']['check_calibration'])
        details = {}
        for split in ('validation', 'check_calibration'):
            z, y = payload['logits'][split], payload['labels'][split]
            if split in label_reference:
                torch.testing.assert_close(y, label_reference[split], rtol=0, atol=0)
            else:
                label_reference[split] = y
            raw, scaled = per_image(z, y), per_image(z, y, fit['temperature'])
            if not torch.equal(raw['prediction'], scaled['prediction']):
                raise AssertionError('Positive temperature changed argmax')
            measured = metrics(raw)
            saved = record['metrics'][split]
            if measured['accuracy'] != saved['accuracy'] or abs(measured['ce']-saved['cross_entropy']) > 1e-6:
                raise AssertionError('Saved metric replay failed')
            details[split] = {'raw': measured, 'temperature_scaled': metrics(scaled)}
            arrays[key, split, 'raw'], arrays[key, split, 'scaled'] = raw, scaled
        models.append({'seed': key[0], 'level': key[1], 'case': key[2], 'temperature_fit': fit, **details})
    pairs, interactions, image_rows = [], [], []
    for seed in (2026, 2027, 2028):
        for case in CASES[1:]:
            for split in ('validation', 'check_calibration'):
                for mode in ('raw', 'scaled'):
                    local = {}
                    for level in ('mild', 'strong'):
                        ref = arrays[(seed, level, 'original'), split, mode]
                        other = arrays[(seed, level, case), split, mode]
                        delta = other['nll']-ref['nll']
                        parts = pair_parts(ref, other)
                        local[level] = {'delta': delta, 'parts': parts, 'ref': ref, 'other': other}
                        pairs.append({'seed': seed, 'level': level, 'case': case, 'split': split, 'mode': mode,
                                      'ce_gap': float(delta.mean()), 'parts': parts, 'tail': tail(delta)})
                    interaction = local['strong']['delta']-local['mild']['delta']
                    by_part = {p: local['strong']['parts'][p]['ce_contribution']-local['mild']['parts'][p]['ce_contribution'] for p in PARTS}
                    if abs(sum(by_part.values())-float(interaction.mean())) > 1e-12:
                        raise AssertionError('Interaction partition failed')
                    interactions.append({'seed': seed, 'case': case, 'split': split, 'mode': mode,
                        'ce_gap_interaction': float(interaction.mean()), 'partition_difference': by_part,
                        'partition_note': 'Each level has its own paired correctness strata; members can change with severity.',
                        'tail': tail(interaction)})
                    if split == 'validation' and mode == 'raw':
                        cal = (arrays[(seed, 'strong', case), split, 'scaled']['nll']-
                               arrays[(seed, 'strong', 'original'), split, 'scaled']['nll']-
                               arrays[(seed, 'mild', case), split, 'scaled']['nll']+
                               arrays[(seed, 'mild', 'original'), split, 'scaled']['nll'])
                        for i, image_id in enumerate(validation_ids):
                            image_rows.append({'seed': seed, 'case': case, 'validation_row': i,
                                'original_image_id': image_id, 'label': int(label_reference[split][i]),
                                'raw_ce_interaction': float(interaction[i]), 'scaled_ce_interaction': float(cal[i])})
    means = []
    for split in ('validation', 'check_calibration'):
        for case in CASES[1:]:
            for mode in ('raw', 'scaled'):
                rows = [r for r in interactions if (r['split'], r['case'], r['mode']) == (split, case, mode)]
                means.append({'split': split, 'case': case, 'mode': mode,
                    'ce_gap_interaction': sum(r['ce_gap_interaction'] for r in rows)/3,
                    'partition_difference': {p: sum(r['partition_difference'][p] for r in rows)/3 for p in PARTS}})
    for case in CASES[1:]:
        actual = next(r['ce_gap_interaction'] for r in means if (r['split'], r['case'], r['mode']) == ('validation', case, 'raw'))
        expected = next(r['ce_gap_interaction'] for r in summary['descriptive_interaction_means'] if r['case'] == case)
        if abs(actual-expected) > 1e-6:
            raise AssertionError('Training-study interaction replay failed')
    result = {'status': 'completed', 'post_hoc_descriptive': True,
        'scientific_network_training': False, 'new_model_forward_passes': 0, 'official_test_inference': False,
        'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__},
        'scope': 'All18fixed-final epoch30saved checkpoints; no epoch/model/policy selection.',
        'temperature_protocol': 'Standard scalar temperature per model fit by NLL on500CHECKlabels; evaluate on1000separate explored validation images. CHECKpost-fit scores are in-sample and not confirmation.',
        'limitations': ['Exploratory, chosen after observing aggregate metric disagreement.',
            'Only3source seeds on the same split, one mixed draw per policy. No significance or equivalence test.',
            'NLL/brier mix calibration and discrimination; ECE depends on bins and sample size.',
            'Temperature scaling is a standard diagnostic, not a causal explanation or a novel method.',
            'Pairwise correctness-stratum memberships can change across compression levels.'],
        'citation_key': 'Guo2017Calibration', 'input_and_source_hashes': sources,
        'held_out_checks': {'check_validation_image_overlap': 0, 'check_supervised_train_overlap': 0,
                            'check_n': 500, 'validation_n': 1000},
        'models': models, 'paired_decompositions': pairs, 'interactions': interactions, 'means': means}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result['figure_hashes'] = plot_analysis(pairs, interactions, means)
    (OUTPUT/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    with (OUTPUT/'validation_image_interactions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(image_rows[0]))
        writer.writeheader()
        writer.writerows(image_rows)
    print(json.dumps({'validation_means': [r for r in means if r['split']=='validation'],
                      'temperature_range': [min(r['temperature_fit']['temperature'] for r in models), max(r['temperature_fit']['temperature'] for r in models)],
                      'verified_models': len(models)}, indent=2))


if __name__ == '__main__':
    main()
