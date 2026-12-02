"""Final real-control metadata report/figures. No model or evaluation-data access."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from scripts.report_structure_repair_diagnostics import report_read_retry
from src.go_no_go_resilient_io import sharing_retry

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/real_valued_control'


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def rows(filename):
    with (OUT/filename).open(encoding='utf-8',newline='') as handle:return list(csv.DictReader(handle))


def sha(path):
    value=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def finalize():
    audit=read(OUT/'completion_audit.json')
    if audit['status']!='passed':raise AssertionError('Numerical audit did not pass')
    for name,value in audit['table_hashes'].items():
        if sha(OUT/name)!=value:raise AssertionError('Real-control table drift')
    expected={'budget_layouts.csv':6,'endpoints.csv':384,'parents.csv':8,'paired_reversals.csv':288,
        'rank_correlations.csv':48,'method_ranks.csv':192}
    if {name:len(rows(name)) for name in expected}!=expected:raise AssertionError('Incomplete real-control tables')
    content=(OUT/'REPORT.md').read_text(encoding='utf-8').split('\n<!-- final-real-control -->')[0]
    primary=[r for r in rows('paired_reversals.csv') if r['primary_pair']=='True' and r['seed']!='mean']
    stronger=[r for r in primary if float(r['Q_equivalent_removal']) in (.5,.75)]
    reversals=sum(r['positive_then_negative']=='True' for r in stronger)
    lines=['','<!-- final-real-control -->','',
        '## Observed scope','',
        f'At50/75% QNN-equivalent removal, sequential direct starts above official GRAIL and finishes below it in {reversals}/{len(stronger)} paired parent/budget/BN cases.',
        'These cases reuse six parents; they are not24independent parent replications.',
        'At25% with frozen BN, mean direct-minus-GRAIL accuracy remains positive after repair on both datasets (+0.10pp CIFAR, +0.33pp EuroSAT).',
        'Thus the reversal also occurs in real CNNs, but is not universal across the tested compression/BN settings. This does not identify a shared causal mechanism or an algebra-only effect.','',
        '## Execution provenance','',
        '[Power and suspension notes](execution_notes.json) retain the original timing records.',
        'An epoch includes30364.9seconds of wall time across system suspension; later sessions include battery work and explicit travel pauses before AC resumption.',
        'Raw wall times are not active GPU time or a fair unadjusted cost comparison; no guessed suspension interval is subtracted. Numerical recipes and frozen sources were unchanged.','',
        '## Parent validation metrics','',
        '| Dataset | Seed | Accuracy (%) | CE | Real parameters |',
        '|---|---:|---:|---:|---:|']
    for r in rows('parents.csv'):
        lines.append(f'| {r["dataset"]} | {r["seed"]} | {100*float(r["accuracy"]):.2f} | {float(r["ce"]):.6f} | {float(r["real_parameters"]):.0f} |')
    lines+=['','## Exact compact budgets and scalar widths','',
        'Widths are chosen solely from trainable parameter counts before validation evaluation. No padding or masked sparsity.','',
        '| Dataset | QNN-equivalent removal | Parameters | Six real scalar widths |',
        '|---|---:|---:|---|']
    for r in rows('budget_layouts.csv'):
        lines.append(f'| {r["dataset"]} | {100*float(r["Q_equivalent_removal"]):.0f}% | {r["real_parameters"]} | {r["scalar_widths"]} |')
    lines+=['','## Within-setting rank association','',
        'Each Spearman correlation pairs four method accuracies before and after repair for ONE parent/budget/recipe.',
        'These are averages of per-parent correlations, not a correlation pooled across datasets/compression levels.',
        'If any seed is undefined, the three-seed mean remains undefined. Ranks of mean accuracies are reported separately in method_ranks.csv.','',
        '| Dataset | QNN-equivalent removal | BN | Mean Spearman A0 vs A30 | Defined seeds |',
        '|---|---:|---|---:|---:|']
    for r in rows('rank_correlations.csv'):
        if r['seed']!='mean':continue
        value=f'{float(r["spearman_0_vs_30"]):+.3f}' if r['spearman_0_vs_30'] else 'undefined'
        lines.append(f'| {r["dataset"]} | {100*float(r["Q_equivalent_removal"]):.0f}% | {r["BN_recipe"]} | {value} | {r["defined_seeds"]}/3 |')
    lines+=['','[Normal-BN ranking curves](ranking_normal_BN.pdf); [frozen-BN ranking curves](ranking_frozen_BN.pdf).',
        'Figure error bars are sample SD across three parent seeds. Native recipe aliases are not independent replicates.',
        '[Numerical audit](completion_audit.json); [reporting audit](reporting_audit.json); [lossless metadata](records.zip).','',
        '**Next required action:** prepare the separate confirmatory protocol for human review. No new parent training or untouched-data evaluation is authorized.','']
    plots()
    temporary=OUT/'REPORT.md.tmp';temporary.write_text(content+'\n'.join(lines),encoding='utf-8');temporary.replace(OUT/'REPORT.md')
    (OUT/'reporting_audit.json').write_text(json.dumps({'status':'passed','model_forward_passes':0,
        'test_access':False,'source_sha256':sha(Path(__file__)),'read_retry_source_sha256':sha(ROOT/'scripts/report_structure_repair_diagnostics.py'),
        'table_counts':expected,'report_sha256':sha(OUT/'REPORT.md'),
        'execution_notes_sha256':sha(OUT/'execution_notes.json'),
        'plot_hashes':{p.name:sha(p) for p in sorted(OUT.glob('*.pdf'))},'confirmatory_runs_authorized':False},indent=2)+'\n',encoding='utf-8')


def plots():
    cache=ROOT/'.cache/matplotlib';cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=rows('endpoints.csv')
    methods=['C_none','official_GRAIL','sequential_GRAIL','sequential_dense_direct']
    labels=['Removal','Official GRAIL','Sequential GRAIL','Sequential direct']
    for recipe in ['normal_BN','frozen_BN']:
        fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
        for i,ds in enumerate(['cifar','eurosat']):
            for j,fraction in enumerate([.25,.5,.75]):
                ax=axes[i,j]
                for method,label in zip(methods,labels):
                    means=[];spread=[]
                    for budget in [0,30]:
                        part=[100*float(r['accuracy']) for r in data if r['seed']!='mean' and
                            (r['dataset'],float(r['Q_equivalent_removal']),r['method'],r['BN_recipe'],int(r['budget']))==
                            (ds,fraction,method,recipe,budget)]
                        means.append(statistics.mean(part));spread.append(statistics.stdev(part))
                    ax.errorbar([0,30],means,yerr=spread,marker='o',label=label,capsize=3)
                ax.set(xticks=[0,30],xlabel='Repair epochs',ylabel='Validation accuracy (%)',ylim=(0,100),
                    title=f'{ds}, QNN-equivalent {100*fraction:.0f}%, {recipe}')
                ax.grid(alpha=.25)
        handles,names=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,names,loc='outside lower center',ncols=4,fontsize=9)
        fig.savefig(OUT/('ranking_'+recipe+'.pdf'));plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    with sharing_retry(OUT),report_read_retry(OUT):
        if args.watch:
            while True:
                status=read(OUT/'state.json')['status']
                if status=='completed':break
                if status in ('failed','interrupted'):raise RuntimeError('Real-control worker '+status)
                time.sleep(10)
        finalize()
    print('Real-control report and figures verified. Confirmatory proposal remains unrun.',flush=True)


if __name__=='__main__':main()
