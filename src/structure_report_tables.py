"""Inline B tables from recorded metadata only; no models, fitting or selection."""
import csv
import json
from pathlib import Path
import statistics


def rows(out,name):
    path=Path(out)/name
    if not path.exists():return []
    with path.open(encoding='utf-8',newline='') as handle:return list(csv.DictReader(handle))


def paired_accuracy(left,right):
    """Strictly positive paired accuracy differences, before display rounding."""
    a={r['seed']:float(r['accuracy']) for r in left}
    b={r['seed']:float(r['accuracy']) for r in right}
    if len(left)!=3 or len(right)!=3 or len(a)!=3 or a.keys()!=b.keys():
        raise ValueError('Three unique matched parent seeds are required')
    difference=[100*(a[s]-b[s]) for s in sorted(a)]
    return {'left':100*statistics.fmean(a.values()),'right':100*statistics.fmean(b.values()),
        'difference':statistics.fmean(difference),'positive':sum(x>0 for x in difference)}


def render_report(out,finished=False):
    out=Path(out)
    progress=json.loads((out/'progress.json').read_text(encoding='utf-8')) if (out/'progress.json').exists() else {}
    state=json.loads((out/'state.json').read_text(encoding='utf-8')) if (out/'state.json').exists() else {}
    lines=['# Structure isolation and repair mechanism B1--B3','',
        '## Hypotheses and fixed definitions','',
        '[Protocol](PROTOCOL.md). Diagnostic, no GO gates, explored validation only, no test access or method selection.',
        'B1a projects each dense output fit immediately before fitting the next site; center/expanded-weight ridge matches C_direct.',
        'B1b fits activation reconstruction maps in the Hamilton family; center/expanded-map ridge matches sequential GRAIL+proj.',
        'The readout is real and its activation map remains unconstrained. Stacked-rank checks document map/kernel constraint equivalence.',
        'B3 fixes BN running buffers, keeps affine parameters trainable and dropout active; all other FT-low settings are unchanged.','',
        '## Measurements','',
        f'Queue status: **{state.get("status","waiting")}**. B1: {progress.get("B1_new_cells",0)}/36 new cells; '
        f'B2: {progress.get("B2_replays",0)}/24 loss replays; B3: {progress.get("B3_endpoints",0)}/240 endpoints.',
        'All inline accuracies are percentages, differences are percentage points (pp), and means require all three parent seeds.',
        'CHECK MSE is the deployed pre-BN consumer-output error against the original parent.','',
        '## B1: matched structure comparisons, zero epochs','',
        'Output difference = **C_direct minus B1a**. Activation difference = **B1b minus sequential GRAIL+proj**.',
        'Positive-seed counts use strictly positive unrounded paired accuracy differences; ties are not positive.',
        'Penalty centers/spaces and real parameter counts match within each pair. The two objectives regularize different variables.','',
        '| Dataset | Removed/site | B1a dense+proj (%) | C_direct (%) | Direct - B1a (pp) | Positive seeds | B1b in-family (%) | Seq. GRAIL+proj (%) | B1b - Seq. GRAIL (pp) | Positive seeds |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    data=rows(out,'B1_structure.csv')
    for ds,label in [('cifar','CIFAR-10'),('eurosat','EuroSAT')]:
        for fraction in [.25,.5,.75]:
            def part(variant):return [r for r in data if r['seed']!='mean' and
                (r['dataset'],float(r['fraction']),r['variant'])==(ds,fraction,variant)]
            variants=['C_direct','output_fit_then_project','activation_fit_in_family','sequential_GRAIL+proj']
            if any(len(part(v))!=3 for v in variants):
                lines.append(f'| {label} | {100*fraction:.0f}% | pending | pending | pending | pending | pending | pending | pending | pending |')
                continue
            output=paired_accuracy(part('C_direct'),part('output_fit_then_project'))
            activation=paired_accuracy(part('activation_fit_in_family'),part('sequential_GRAIL+proj'))
            lines.append(f'| {label} | {100*fraction:.0f}% | {output["right"]:.2f} | {output["left"]:.2f} | {output["difference"]:+.2f} | {output["positive"]}/3 | '
                f'{activation["left"]:.2f} | {activation["right"]:.2f} | {activation["difference"]:+.2f} | {activation["positive"]}/3 |')
    ranks=rows(out,'B1_rank_checks.csv')
    full=sum(r['full_column_rank']=='True' for r in ranks)
    lines+=['',f'**Rank check: {full}/{len(ranks)} available convolution constraints have full column rank** (90 expected).']
    deficient=[r for r in ranks if r['full_column_rank']!='True']
    if deficient:
        lines+=['','Rank-deficient cases; the map restriction can be stricter than the folded-kernel constraint:','']
        for r in deficient:
            lines.append(f'- {r["dataset"]}, seed {r["seed"]}, removal {r["fraction"]}, site {r["site_index"]}: rank {r["stacked_rank"]}/{r["stacked_columns"]}.')
    elif len(ranks)==90:
        lines.append('No rank-deficient constraints were found. Full column rank supplies a Hamilton left inverse and the stated map/kernel constraint equivalence.')
    lines+=['','[B1 absolute accuracy, CE, CHECK MSE and parameter counts](B1_structure.csv); [per-seed differences](B1_paired_differences.csv); '
        '[per-site CHECK](B1_CHECK_sites.csv); [ranks and singular values](B1_rank_checks.csv).',
        'The paired-difference CSV retains new-minus-reference signs; only the output comparison is reversed in the inline table to show C_direct minus B1a.','',
        '## B2: augmentation, batch-stat BN and first-epoch loss spikes','',
        'Augmentation and batch-stat BN changes are relative to normal zero-epoch inference. BN validation probes keep dropout disabled.',
        'Spike = maximum CE over every first-epoch training minibatch / iteration1 CE before its update. Each seed has its own ratio; the table averages those ratios.',
        'Spike3 and Spike30 retain the complete3/30epoch cosine schedules; only the first epoch is replayed. Training includes dropout, augmentation and AMP.','',
        '| Dataset | Removed/site | Method | Normal accuracy (%) | Augmentation change (pp) | Batch-stat BN change (pp) | Batch-stat BN accuracy (%) | Spike3 | Spike30 |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    modes=rows(out,'B2_BN_augmentation.csv');losses=rows(out,'B2_loss_spikes.csv')
    for ds,label in [('cifar','CIFAR-10'),('eurosat','EuroSAT')]:
        for fraction in [.5,.75]:
            for method in ['C_direct','A6']:
                mode=next((r for r in modes if r['seed']=='mean' and
                    (r['dataset'],float(r['fraction']),r['method'])==(ds,fraction,method)),None)
                spikes=[next((r for r in losses if r['seed']=='mean' and
                    (r['dataset'],float(r['fraction']),r['method'],int(r['horizon']))==(ds,fraction,method,horizon)),None) for horizon in [3,30]]
                if mode is None or any(r is None for r in spikes):
                    lines.append(f'| {label} | {100*fraction:.0f}% | {method} | pending | pending | pending | pending | pending | pending |')
                    continue
                lines.append(f'| {label} | {100*fraction:.0f}% | {method} | {100*float(mode["accuracy"]):.2f} | '
                    f'{float(mode["augmentation_accuracy_change_pp"]):+.2f} | {float(mode["batch_bn_accuracy_change_pp"]):+.2f} | '
                    f'{100*float(mode["batch_bn_accuracy"]):.2f} | {float(spikes[0]["spike_ratio"]):.3f} | {float(spikes[1]["spike_ratio"]):.3f} |')
    lines+=['','A6 = direct fitting at sites0--4, plain removal at the real readout (site5).',
        '[All validation modes and CE](B2_modes.csv); [BN/augmentation changes, including their combination](B2_BN_augmentation.csv); '
        '[per-seed initial/max loss and spike ratios](B2_loss_spikes.csv).','',
        '## B3: normal versus frozen BN at3and30epochs','']
    if not finished:
        lines+=['**In progress.** The single complete table for all five methods and both budgets will appear after the queue and numerical audit finish.',
            'No incomplete seed averages are substituted. [Recorded endpoints](B3_repair.csv); [recorded paired differences](B3_paired_differences.csv).']
    else:
        data=rows(out,'B3_repair.csv')
        lines+=['All120frozen-BN endpoints retain fixed running buffers with trainable affine parameters. Other FT-low settings are identical.',
            'Original84normal controls are reused and36missing normal controls are new. Budgets3and30have separate full cosine schedules.',
            'Paired differences = frozen minus normal, averaged over the three matched parent seeds.','',
            '| Dataset | Removed/site | Method | Epochs | Normal BN (%) | Frozen BN (%) | Paired difference (pp) | CE difference | CHECK MSE difference |',
            '|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for r in rows(out,'B3_paired_differences.csv'):
            if r['seed']!='mean':continue
            def find(recipe):return next(x for x in data if x['seed']=='mean' and
                (x['dataset'],x['fraction'],x['method'],x['budget'],x['recipe'])==
                (r['dataset'],r['fraction'],r['method'],r['budget'],recipe))
            normal,frozen=find('normal_BN'),find('frozen_BN')
            label='CIFAR-10' if r['dataset']=='cifar' else 'EuroSAT'
            lines.append(f'| {label} | {100*float(r["fraction"]):.0f}% | {r["method"]} | {r["budget"]} | '
                f'{100*float(normal["accuracy"]):.2f} | {100*float(frozen["accuracy"]):.2f} | '
                f'{float(r["accuracy_difference_pp"]):+.2f} | {float(r["ce_difference"]):+.5f} | {float(r["CHECK_mse_difference"]):+.5g} |')
        lines+=['','[All endpoints, CE and CHECK values](B3_repair.csv); [per-seed frozen-minus-normal differences](B3_paired_differences.csv).']
    lines+=['','## Interpretation and limitations','',
        'All outcomes, including negative accuracy/CE changes, are retained. BN and readout effects may interact.',
        'These are diagnostic interventions in the specified protocol, not a universal mechanism or selected deployment rule.',
        'Any future method rule must use FIT/CHECK and be proposed to the user before use.',
        'Earlier studies used official tests; this extension adds no test inference.']
    if finished:
        lines+=['','[Structure-pair figure](structure_pairs.pdf); [frozen-BN figure](frozen_bn.pdf); '
            '[numerical audit](completion_audit.json); [reporting audit](reporting_audit.json); [lossless metadata](records.zip).']
    return '\n'.join(lines)+'\n'
