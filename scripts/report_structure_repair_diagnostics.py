"""Consolidate B1--B3 metadata into human tables/figures; no model inference."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

from src.structure_report_tables import render_report
from src.go_no_go_resilient_io import sharing_retry

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/structure_repair_diagnostics'


@contextmanager
def report_read_retry(root,timeout=10.,interval=.05):
    """Retry study-local metadata read opens; never hide a persistent denial.

    Windows io.open can expose a sharing violation as errno13 without winerror.
    Existing write/rename retries do not cover that measured failure mode.
    """
    root=Path(root).resolve();original=Path.open
    def opening(path,*args,**kwargs):
        mode=kwargs.get('mode',args[0] if args else 'r')
        if any(flag in mode for flag in 'wax+') or not Path(path).resolve().is_relative_to(root):
            return original(path,*args,**kwargs)
        started=time.monotonic();attempt=0
        while True:
            try:return original(path,*args,**kwargs)
            except PermissionError:
                if time.monotonic()-started>=timeout:raise
                attempt+=1
                print(f'REPORT READ RETRY {attempt}: {path}',file=sys.stderr,flush=True)
                time.sleep(interval)
    with patch.object(Path,'open',opening):yield


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def rows(filename):
    with (OUT/filename).open(encoding='utf-8',newline='') as handle:return list(csv.DictReader(handle))


def sha(path):
    value=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def write_inline(finished=False):
    content=render_report(OUT,finished=finished)
    target=OUT/'REPORT.md'
    if target.exists() and target.read_text(encoding='utf-8')==content:return
    temporary=OUT/'REPORT.md.tmp'
    temporary.write_text(content,encoding='utf-8')
    temporary.replace(target)


def finalize():
    audit=read(OUT/'completion_audit.json')
    if audit['status']!='passed':raise AssertionError('Numerical audit did not pass')
    for name,value in audit['table_hashes'].items():
        if sha(OUT/name)!=value:raise AssertionError('B table changed: '+name)
    expected={'B1_structure.csv':96,'B1_paired_differences.csv':48,'B1_rank_checks.csv':90,
        'B1_CHECK_sites.csv':432,'B2_modes.csv':64,'B2_BN_augmentation.csv':32,
        'B2_loss_spikes.csv':64,'B3_repair.csv':320,'B3_paired_differences.csv':160}
    if {name:len(rows(name)) for name in expected}!=expected:raise AssertionError('B tables incomplete')
    frozen=[read(p) for p in (OUT/'runs'/'B3').glob('*/*/*/*/*/frozen_BN/result.json')]
    if len(frozen)!=120 or any(not r['BN_buffers_fixed_verified'] or not r['BN_affine_trainable'] for r in frozen):
        raise AssertionError('Frozen BN integrity records incomplete')
    plots()
    write_inline(finished=True)
    (OUT/'reporting_audit.json').write_text(json.dumps({'status':'passed','model_forward_passes':0,
        'test_access':False,'table_counts':expected,'BN_frozen_endpoints_verified':120,
        'source_sha256':sha(Path(__file__)),
        'inline_helper_sha256':sha(ROOT/'src/structure_report_tables.py'),
        'report_sha256':sha(OUT/'REPORT.md'),
        'B1_output_difference':'C_direct minus B1a',
        'B1_activation_difference':'B1b minus sequential GRAIL+proj',
        'positive_seed_rule':'strictly positive unrounded paired accuracy; ties excluded',
        'plot_hashes':{p.name:sha(p) for p in sorted(OUT.glob('*.pdf'))}},indent=2)+'\n',encoding='utf-8')


def plots():
    cache=ROOT/'.cache/matplotlib';cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=rows('B1_paired_differences.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for i,ds in enumerate(['cifar','eurosat']):
        for j,variant in enumerate(['output_fit_then_project','activation_fit_in_family']):
            ax=axes[i,j];means=[];spread=[]
            for fraction in [.25,.5,.75]:
                sign=-1 if variant=='output_fit_then_project' else 1
                values=[sign*float(r['accuracy_difference_pp']) for r in data if r['seed']!='mean' and
                    r['dataset']==ds and float(r['fraction'])==fraction and r['variant']==variant]
                means.append(statistics.mean(values));spread.append(statistics.stdev(values))
            ax.errorbar([25,50,75],means,yerr=spread,marker='o',capsize=3)
            ax.axhline(0,color='black',linewidth=.8)
            ax.set(xticks=[25,50,75],xlabel='Units removed per site (%)',
                ylabel='C_direct minus B1a (pp)' if j==0 else 'B1b minus sequential GRAIL+proj (pp)',
                title=ds+' / '+('output objective' if j==0 else 'activation objective'))
            ax.grid(alpha=.25)
    fig.savefig(OUT/'structure_pairs.pdf');plt.close(fig)
    data=rows('B3_paired_differences.csv');methods=['C_direct','A6','C_none','GRAIL+proj','sequential_GRAIL+proj']
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for i,ds in enumerate(['cifar','eurosat']):
        for j,fraction in enumerate([.5,.75]):
            ax=axes[i,j];means=[];spread=[]
            for method in methods:
                values=[float(r['accuracy_difference_pp']) for r in data if r['seed']!='mean' and
                    r['dataset']==ds and float(r['fraction'])==fraction and r['method']==method and r['budget']=='30']
                means.append(statistics.mean(values));spread.append(statistics.stdev(values))
            ax.bar(range(5),means,yerr=spread,capsize=3)
            ax.axhline(0,color='black',linewidth=.8)
            ax.set(xticks=range(5),xticklabels=['Direct','A6','Removal','GRAIL+proj','Seq. GRAIL+proj'],
                ylabel='Frozen minus normal accuracy (pp)',title=f'{ds}, {100*fraction:.0f}% removed,30epochs')
            ax.tick_params(axis='x',labelrotation=20);ax.grid(axis='y',alpha=.25)
    fig.savefig(OUT/'frozen_bn.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    with sharing_retry(OUT),report_read_retry(OUT):
        if args.preview:
            write_inline(finished=False)
            print('Inline B1/B2 tables refreshed; B3 remains pending.',flush=True)
            return
        if args.watch:
            while True:
                status=read(OUT/'state.json')['status']
                if status=='completed':break
                write_inline(finished=False)
                if status in ('failed','interrupted'):raise RuntimeError('B worker '+status)
                time.sleep(1)
        finalize()
    print('B1--B3 inline report, plots and reporting audit complete.',flush=True)


if __name__=='__main__':main()
