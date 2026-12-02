"""Consolidate completed attribution tables and plots, without model inference."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/attribution_ablation'


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def rows(filename):
    with (OUT/filename).open(encoding='utf-8',newline='') as handle:
        return list(csv.DictReader(handle))


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def finalize():
    audit=read(OUT/'completion_audit.json')
    if audit['status']!='passed':raise AssertionError('Numerical audit has not passed')
    for name,value in audit['tables'].items():
        if digest(OUT/name)!=value:raise AssertionError('Completed table drift: '+name)
    expected={'A1_A3_factorial.csv':192,'A1_A3_CHECK_sites.csv':864,'A4_parents.csv':8,
        'A5_BN_augmentation.csv':48,'A5_loss_spikes.csv':96,'A6_readout_ablation.csv':128}
    if {name:len(rows(name)) for name in expected}!=expected:raise AssertionError('Incomplete reporting tables')
    content=(OUT/'REPORT.md').read_text(encoding='utf-8').split('\n<!-- consolidated-numbers -->')[0]
    lines=['','<!-- consolidated-numbers -->','',
        '## A4: parent validation numbers','',
        '| Dataset | Seed | Accuracy (%) | CE | Real parameters |',
        '|---|---:|---:|---:|---:|']
    for r in rows('A4_parents.csv'):
        lines.append(f'| {r["dataset"]} | {r["seed"]} | {100*float(r["accuracy"]):.2f} | {float(r["ce"]):.6f} | {float(r["real_parameters"]):.0f} |')
    lines+=['','## A5b: zero-epoch changes under BN/augmentation','',
        'Three-seed means; pp denotes percentage points versus standard validation inference. Dropout remains disabled.',
        'Joint BN+augmentation is provided separately from either intervention alone.','',
        '| Dataset | Removed/site | Method | Normal accuracy (%) | Augmentation change (pp) | Batch-stat BN change (pp) | Joint change (pp) |',
        '|---|---:|---|---:|---:|---:|---:|']
    for r in rows('A5_BN_augmentation.csv'):
        if r['seed']!='mean':continue
        lines.append(f'| {r["dataset"]} | {100*float(r["fraction"]):.0f}% | {r["method"]} | {100*float(r["accuracy"]):.2f} | {float(r["augmentation_accuracy_change_pp"]):+.2f} | {float(r["batch_bn_accuracy_change_pp"]):+.2f} | {float(r["combined_accuracy_change_pp"]):+.2f} |')
    lines+=['','## A5c: first-epoch spike numbers','',
        'Initial loss is the first augmented training minibatch CE before its update. The maximum spans ALL first-epoch batches.',
        'Ratios are computed per seed, then averaged. Mean(max/initial) generally differs from mean(max)/mean(initial).',
        'Each replay matches the old first-epoch metrics and all previously sampled every10iteration losses exactly.','',
        '| Dataset | Removed/site | Method | Schedule horizon | Mean initial CE | Mean maximum CE | Mean spike ratio |',
        '|---|---:|---|---:|---:|---:|---:|']
    for r in rows('A5_loss_spikes.csv'):
        if r['seed']!='mean':continue
        lines.append(f'| {r["dataset"]} | {100*float(r["fraction"]):.0f}% | {r["method"]} | {r["horizon"]} | {float(r["initial_loss"]):.5f} | {float(r["max_loss"]):.5f} | {float(r["spike_ratio"]):.3f} |')
    lines+=['','## A6: last-site compensation ablation','',
        'Three-seed means. The ablation uses original C_direct alpha0.001 at sites0--4 and C_none at site5.',
        'The30epoch repair schedule is unchanged. This is diagnostic; no site rule was selected.','',
        '| Dataset | Removed/site | Budget | Method | Accuracy (%) | CE | CHECK MSE | Real parameters |',
        '|---|---:|---:|---|---:|---:|---:|---:|']
    for r in rows('A6_readout_ablation.csv'):
        if r['seed']!='mean':continue
        lines.append(f'| {r["dataset"]} | {100*float(r["fraction"]):.0f}% | {r["budget"]} | {r["method"]} | {100*float(r["accuracy"]):.2f} | {float(r["ce"]):.5f} | {float(r["CHECK_mse"]):.5g} | {float(r["real_parameters"]):.0f} |')
    lines+=['','[Factorial plot](factorial.pdf), [readout-ablation plot](readout_ablation.pdf).',
        '[Numerical audit](completion_audit.json), [reporting audit](reporting_audit.json), [lossless metadata](records.zip).','']
    plots()
    temporary=OUT/'REPORT.md.tmp'
    temporary.write_text(content+'\n'.join(lines),encoding='utf-8')
    temporary.replace(OUT/'REPORT.md')
    record={'status':'passed','model_forward_passes':0,'test_access':False,'tables':audit['tables'],
        'report_sha256':digest(OUT/'REPORT.md'),'reporting_source_sha256':digest(Path(__file__)),
        'plots':{p.name:digest(p) for p in sorted(OUT.glob('*.pdf'))},'table_counts':expected}
    (OUT/'reporting_audit.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')


def plots():
    cache=ROOT/'.cache/matplotlib';cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    data=rows('A1_A3_factorial.csv')
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    cells=[('activation','dense','Activation / dense'),('activation','hamilton','Activation / +projection'),
           ('output','dense','Output / dense'),('output','hamilton','Output / Hamilton')]
    for i,ds in enumerate(['cifar','eurosat']):
        for j,fraction in enumerate([.25,.5,.75]):
            ax=axes[i,j]
            for objective,structure,label in cells:
                values=[];spread=[]
                for sequential in ['False','True']:
                    part=[r for r in data if r['dataset']==ds and float(r['fraction'])==fraction and
                        r['objective']==objective and r['structure']==structure and r['sequential']==sequential and r['seed']!='mean']
                    accuracies=[100*float(r['accuracy']) for r in part]
                    values.append(statistics.mean(accuracies));spread.append(statistics.stdev(accuracies))
                ax.errorbar([0,1],values,yerr=spread,marker='o',label=label,capsize=3)
            ax.set(xticks=[0,1],xticklabels=['Parent inputs','Sequential inputs'],ylabel='Validation accuracy (%)',
                title=f'{ds}, {100*fraction:.0f}% removed/site',ylim=(0,100))
            ax.grid(alpha=.25)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=4,fontsize=9)
    fig.savefig(OUT/'factorial.pdf');plt.close(fig)
    data=rows('A6_readout_ablation.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    methods=[('direct_sites_0_4_plain_site_5','Direct except readout'),('C_direct','Full direct'),
             ('GRAIL+proj','GRAIL+projection'),('C_none','Plain removal')]
    for i,ds in enumerate(['cifar','eurosat']):
        for j,fraction in enumerate([.5,.75]):
            ax=axes[i,j]
            for method,label in methods:
                values=[];spread=[]
                for budget in [0,30]:
                    part=[r for r in data if r['dataset']==ds and float(r['fraction'])==fraction and
                        r['method']==method and int(r['budget'])==budget and r['seed']!='mean']
                    values.append(statistics.mean(100*float(r['accuracy']) for r in part))
                    spread.append(statistics.stdev(100*float(r['accuracy']) for r in part))
                ax.errorbar([0,30],values,yerr=spread,marker='o',label=label,capsize=3)
            ax.set(xticks=[0,30],xlabel='Repair epochs',ylabel='Validation accuracy (%)',
                title=f'{ds}, {100*fraction:.0f}% removed/site',ylim=(0,100))
            ax.grid(alpha=.25)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=4,fontsize=9)
    fig.savefig(OUT/'readout_ablation.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    if args.watch:
        while True:
            state=read(OUT/'state.json')
            if state['status']=='completed':break
            if state['status'] in ['failed','interrupted']:raise RuntimeError('Attribution worker '+state['status'])
            time.sleep(20)
    finalize()
    print('Attribution tables, report and figures verified.',flush=True)


if __name__=='__main__':main()
