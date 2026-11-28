"""Post hoc signed trajectory summaries; no inference, selection or new training."""
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/paper-tooling/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def curve(row, metric):
    assert [h['epoch'] for h in row['history']] == list(range(1, 31))
    assert row['snapshots'][0]['epoch'] == 0
    a = np.array([row['snapshots'][0]['metrics']['validation'][metric]]+
                 [h['validation'][metric] for h in row['history']])
    assert np.isfinite(a).all()
    return a*(100 if metric == 'accuracy' else 1)


def signed_mean_area(values):
    """Trapezoidal mean over 30 unit intervals, retaining negative contributions."""
    return float(np.sum((values[:-1]+values[1:])/2)/30)


def main():
    folders = {'fixed_set': 'results/grouping_repair_curve',
               'changing_set': 'results/component_selection_study'}
    records, source_hashes = [], {}
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), layout='constrained')
    for si, (study, folder) in enumerate(folders.items()):
        path = ROOT/folder/'summary.json'
        source_hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        source = json.loads(path.read_text())
        assert source['status'] == 'completed' and len(source['results']) == 18
        reference = 'original' if study == 'fixed_set' else 'unit_search'
        cases = ['role_100_0', 'free_100_0'] if study == 'fixed_set' else ['component_search', 'unit_energy']
        for di, dataset in enumerate(('cifar10', 'eurosat')):
            rows = {(r['seed'], r['case']): r for r in source['results'] if r['dataset'] == dataset}
            ax = axes[si, di]
            for case, color in zip(cases, ('#26798e', '#bd641f')):
                gaps = []
                for seed in (2026, 2027, 2028):
                    ref, other = rows[seed, reference], rows[seed, case]
                    a, b = curve(ref, 'accuracy'), curve(other, 'accuracy')
                    ce, ce_other = curve(ref, 'cross_entropy'), curve(other, 'cross_entropy')
                    gap, ce_gap = a-b, ce_other-ce
                    gaps.append(gap)
                    counts = other['optimizer_counts']
                    records.append({'study': study, 'dataset': dataset, 'seed': seed,
                        'reference': reference, 'case': case,
                        'initial_reference_accuracy_pct': float(a[0]), 'initial_case_accuracy_pct': float(b[0]),
                        'final_reference_accuracy_pct': float(a[-1]), 'final_case_accuracy_pct': float(b[-1]),
                        'initial_reference_minus_case_pp': float(gap[0]),
                        'final_reference_minus_case_pp': float(gap[-1]),
                        'signed_time_mean_accuracy_gap_pp': signed_mean_area(gap),
                        'signed_time_mean_ce_case_minus_reference': signed_mean_area(ce_gap),
                        'final_ce_case_minus_reference': float(ce_gap[-1]),
                        'successful_updates': counts['successful'], 'attempted_updates': counts['attempted'],
                        'recorded_training_loop_seconds_excludes_some_evaluation': sum(h['epoch_seconds'] for h in other['history'])})
                    ax.plot(range(31), gap, color=color, alpha=.2, lw=.7)
                ax.plot(range(31), np.mean(gaps, axis=0), color=color, lw=2, label=case)
            ax.axhline(0, color='.4', ls='--', lw=.7)
            ax.set_title(dataset.upper()+': '+study.replace('_', ' '))
            ax.set_xlabel('Repair epoch')
            ax.set_ylabel(reference+' minus comparator (pp)')
            ax.grid(alpha=.15)
            ax.legend(fontsize=7, frameon=False)
    output = ROOT/'results/repair_cost_analysis'
    output.mkdir(parents=True, exist_ok=True)
    with (output/'seed_results.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    means = []
    keys = sorted({(r['study'], r['dataset'], r['case']) for r in records})
    for study, dataset, case in keys:
        subset = [r for r in records if (r['study'], r['dataset'], r['case']) == (study, dataset, case)]
        means.append({'study': study, 'dataset': dataset, 'case': case, 'source_seeds': 3,
                      **{k: float(np.mean([r[k] for r in subset])) for k in records[0]
                         if k not in ('study', 'dataset', 'seed', 'reference', 'case')}})
    paths = [output/'recovery_gaps.png', output/'recovery_gaps.pdf']
    fig.savefig(paths[0], dpi=180)
    fig.savefig(paths[1], metadata={'CreationDate': None, 'ModDate': None, 'Author': ''})
    plt.close(fig)
    source_hashes['scripts/summarize_repair_cost.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    value = {'status': 'completed', 'post_hoc_descriptive': True, 'test_evaluated': False,
             'new_inference': False, 'epochs': list(range(31)), 'source_hashes': source_hashes,
             'signed_mean_area_definition': 'sum((gap[t]+gap[t+1])/2,t=0..29)/30; no clipping',
             'means': means, 'seeds': records,
             'figure_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (output/'summary.json').write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    lines = ['# Recovery cost from the saved 30-epoch trajectories', '', '## Hypothesis / scope', '',
        'Post hoc descriptive analysis: initial damage, integrated recovery gap and final quality are different quantities. No new inference or SGD. Fixed retained sets and changing-set selection remain separate interventions.', '',
        '## Measured means over three source seeds', '',
        '| Study | Setting | Comparator | Initial gap (pp) | Final gap (pp) | Signed mean gap, epochs0--30 (pp) | Mean CE gap over trajectory |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in means:
        lines.append(f"|{r['study']}|{r['dataset']}|{r['case']}|{r['initial_reference_minus_case_pp']:.3f}|{r['final_reference_minus_case_pp']:.3f}|{r['signed_time_mean_accuracy_gap_pp']:.3f}|{r['signed_time_mean_ce_case_minus_reference']:.6f}|")
    lines += ['', 'Accuracy signs: reference minus comparator. CE signs: comparator minus reference. References are original grouping for fixed-set studies and unit_search for changing-set studies. Positive values favor the reference; negative values favor the comparator.', '',
        'The integral is a trapezoidal approximation from saved epoch endpoints divided by30. It is measured in pp averaged over the prescribed epoch horizon, not epochs saved, FLOPs, a continuous-time observation or an equivalence threshold. The large initial gap contributes half one epoch interval; interpolation within that interval is not measured.', '',
        '## Seed-level measurements', '',
        '| Study | Setting | Comparator | Seed | Final gap (pp) | Signed mean accuracy gap (pp) | Signed mean CE gap | Successful/attempted |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"|{r['study']}|{r['dataset']}|{r['case']}|{r['seed']}|{r['final_reference_minus_case_pp']:.3f}|{r['signed_time_mean_accuracy_gap_pp']:.3f}|{r['signed_time_mean_ce_case_minus_reference']:.6f}|{r['successful_updates']}/{r['attempted_updates']}|")
    lines += ['', '## Interpretation and limits', '',
        'Fixed-set mixing has both an initial penalty and a recovery cost over the chosen schedule. Long repair greatly narrows the accuracy gap; CIFAR final CE reverses the mean ranking, so accuracy alone does not establish uniformly better classification. The changing-set comparisons are much smaller and do not show a consistent benefit of component regrouping.', '',
        'All seed values and signs are retained. No best epoch, p-value, practical equivalence, causally isolated dataset effect or general repair-time predictor is claimed. Three source parents and the previously explored validation split limit confirmation. One full-network mixed draw per policy is not a sampling distribution of all possible assignments. Per-image uncertainty and source-parent variation are different levels; this report does not estimate a confidence interval.', '',
        'Recorded training-loop seconds omit some evaluations/checkpoint/refitting overhead and do not include parent training. They cannot justify an end-to-end speedup or a compute-matched comparison. Actual optimizer counts are in the CSV.', '',
        '[Plot](recovery_gaps.png), [PDF](recovery_gaps.pdf), [all numerical values](seed_results.csv).', '']
    (output/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(means, indent=2))


if __name__ == '__main__':
    main()
