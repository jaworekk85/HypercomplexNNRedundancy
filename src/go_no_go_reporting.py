"""Paired pilot figures and explicit smallest-tested-budget summaries."""
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from src.go_no_go_decision import accuracy


def contrasts(rows,selection,left,right,ds,fraction,budget,recipe='FT-low'):
    lookup={(r['seed'],r['method']):r for r in rows if r['dataset']==ds and
        r['selection']==selection and r['fraction']==fraction and r['budget']==budget and
        r['repair_recipe']==recipe and r['label_setting']=='CE'}
    if not all((s,m) in lookup for s in (2026,2027,2028) for m in (left,right)):return None
    return [accuracy(lookup[s,left])-accuracy(lookup[s,right]) for s in (2026,2027,2028)]


def analyze(rows,out,selection):
    out=Path(out);crossovers=[]
    for ds in ('cifar','eurosat'):
        for fraction in (.25,.5,.75):
            for right in ('C_none','GRAIL+proj'):
                curve=[]
                for budget in (0,1,3,10,30):
                    values=contrasts(rows,selection,'C_direct',right,ds,fraction,budget)
                    if values is not None:
                        mean=sum(values,Fraction())/3
                        curve.append({'budget':budget,'mean_gain_pp':float(mean),'below_half_pp':mean<Fraction(1,2)})
                crossed=next((p['budget'] for p in curve if p['below_half_pp']),None)
                crossovers.append({'dataset':ds,'fraction':fraction,'selection':selection,'contrast':'C_direct - '+right,
                    'curve':curve,'smallest_tested_budget_below_half_pp':crossed,
                    'nonmonotone':any(b['mean_gain_pp']>a['mean_gain_pp'] for a,b in zip(curve,curve[1:])),
                    'coverage':'complete_through30' if any(p['budget']==30 for p in curve) else 'partial',
                    'interpretation':'No continuous crossover or convergence claim; missing budgets are unmeasured.'})
    (out/'crossover_budgets.json').write_text(json.dumps(crossovers,indent=2),encoding='utf-8')
    lines=['','## Paired E0 differences versus GRAIL+proj','',
        '| Dataset | Removed | Epochs | Method | Seed2026 /2027 /2028 (pp) | Mean (pp) |',
        '|---|---:|---:|---|---|---:|']
    for ds in ('cifar','eurosat'):
        for fraction in (.25,.5,.75):
            for budget in (0,1,3):
                for method in ('C_none','C_bn','C_merge','GRAIL-dense','C_feat','C_direct'):
                    values=contrasts(rows,'S1',method,'GRAIL+proj',ds,fraction,budget)
                    if values is not None:lines.append(f'| {ds} | {fraction} | {budget} | {method} | '+
                        ' / '.join(f'{float(v):+.2f}' for v in values)+f' | {float(sum(values)/3):+.2f} |')
    lines+=['','## Smallest tested repair budget below0.5pp','',
        '| Dataset | Removed | Contrast | Smallest tested budget | Coverage | Nonmonotone |',
        '|---|---:|---|---|---|---|']
    for r in crossovers:
        value=r['smallest_tested_budget_below_half_pp']
        lines.append(f"| {r['dataset']} | {r['fraction']} | {r['contrast']} | {value if value is not None else 'not observed'} | {r['coverage']} | {r['nonmonotone']} |")
    lines+=['','This is a discrete, signed mean contrast. It does not estimate an untested crossover or prove permanent disappearance.','',
        '## Interpretation boundaries','',
        'A one-seed initial gain is not the registered two-dataset/three-seed GO result.',
        'A passing zero-repair gate does not establish a persistent repair advantage; E2 tests that separately.',
        'A negative gate remains a measured negative result; the grouping checkpoint is preserved, not declared publication-ready.',
        'S0 draws are averaged within parent for plotting, never counted as three extra training seeds.','']
    with (out/'REPORT_go_no_go.md').open('a',encoding='utf-8') as handle:handle.write('\n'.join(lines))
    figures(rows,out,selection)
    return crossovers


def figures(rows,out,selection):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(out)/'figures';folder.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
    methods=('C_none','C_bn','C_merge','GRAIL-dense','C_feat','C_direct')
    for di,ds in enumerate(('cifar','eurosat')):
        for fi,fraction in enumerate((.25,.5,.75)):
            ax=axes[di,fi];ax.axhline(0,color='black',lw=.7)
            for method in methods:
                points=[]
                for budget in (0,1,3):
                    values=contrasts(rows,'S1',method,'GRAIL+proj',ds,fraction,budget)
                    if values is not None:points.append((budget,[float(v) for v in values]))
                if points:
                    x=[p[0] for p in points];y=np.array([p[1] for p in points])
                    line,=ax.plot(x,y.mean(1),marker='o',label=method)
                    for seed in range(3):ax.plot(x,y[:,seed],color=line.get_color(),lw=.6,alpha=.3)
            ax.set_title(f'{ds}, removed {int(100*fraction)}%');ax.set_xlabel('Separate repair budget (epochs)');ax.set_ylabel('Accuracy gain vs GRAIL+proj (pp)')
    axes[0,0].legend(fontsize=7);fig.suptitle('E0 paired gains: means and three parent seeds; incomplete panels stay empty')
    fig.tight_layout();fig.savefig(folder/'E0_paired_gains.png',dpi=170);fig.savefig(folder/'E0_paired_gains.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for di,ds in enumerate(('cifar','eurosat')):
        for fi,fraction in enumerate((.25,.5,.75)):
            ax=axes[di,fi]
            for method in ('C_direct','GRAIL+proj','C_none','C_bn','scratch'):
                points=[]
                for budget in (0,1,3,10,30,50):
                    selected=[r for r in rows if r['dataset']==ds and r['fraction']==fraction and r['selection']==selection and
                        r['method']==method and r['budget']==budget and r['repair_recipe']=='FT-low' and r['label_setting']=='CE']
                    values={r['seed']:100*r['validation_accuracy'] for r in selected}
                    if len(values)==3:points.append((budget,np.mean(list(values.values()))))
                if points:ax.plot([p[0] for p in points],[p[1] for p in points],marker='o',label=method)
            ax.set_title(f'{ds}, removed {int(100*fraction)}%');ax.set_xlabel('Separate complete budget (epochs)');ax.set_ylabel('Validation accuracy (%)')
    axes[0,0].legend(fontsize=7);fig.suptitle(f'E2: {selection}; equal final endpoints, no best-epoch selection')
    fig.tight_layout();fig.savefig(folder/'E2_repair_budgets.png',dpi=170);fig.savefig(folder/'E2_repair_budgets.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    labels=[f'S{i}' for i in range(8)]
    for di,ds in enumerate(('cifar','eurosat')):
        for bi,budget in enumerate((0,1)):
            ax=axes[di,bi];ax.axhline(0,color='black',lw=.7)
            base={r['seed']:100*r['validation_accuracy'] for r in rows if r['dataset']==ds and
                r['fraction']==.5 and r['budget']==budget and r['selection']=='S1' and r['method']=='C_direct' and r['phase']=='E1'}
            for si,sel in enumerate(labels):
                gains=[]
                for seed in (2026,2027,2028):
                    selected=[r for r in rows if r['phase']=='E1' and r['dataset']==ds and r['seed']==seed and
                        r['fraction']==.5 and r['budget']==budget and r['selection']==sel]
                    need=3 if sel=='S0' else 1
                    if seed in base and len(selected)==need:gains.append(np.mean([100*r['validation_accuracy'] for r in selected])-base[seed])
                if len(gains)==3:
                    ax.scatter([si]*3,gains,s=15,alpha=.5);ax.scatter([si],[np.mean(gains)],marker='_',s=150,color='black')
            ax.set_xticks(range(8),labels);ax.set_ylabel('Paired accuracy gain vs S1 (pp)');ax.set_title(f'{ds}, 50% removal, {budget} epochs')
    fig.suptitle('E1: three parent seeds; S0 draws averaged within each seed')
    fig.tight_layout();fig.savefig(folder/'E1_selection_gains.png',dpi=170);fig.savefig(folder/'E1_selection_gains.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for di,ds in enumerate(('cifar','eurosat')):
        for bi,budget in enumerate((10,30)):
            ax=axes[di,bi];ax.axhline(0,color='black',lw=.7)
            for right in ('C_none','GRAIL+proj'):
                points=[]
                for ri,recipe in enumerate(('FT-low','LR-rewind')):
                    values=contrasts(rows,selection,'C_direct',right,ds,.75,budget,recipe)
                    if values is not None:points.append((ri,[float(v) for v in values]))
                if points:
                    x=[p[0] for p in points];y=np.array([p[1] for p in points]);line,=ax.plot(x,y.mean(1),marker='o',label='direct - '+right)
                    for seed in range(3):ax.plot(x,y[:,seed],alpha=.3,color=line.get_color(),lw=.6)
            ax.set_xticks([0,1],['FT-low','LR-rewind']);ax.set_ylabel('Paired accuracy gain (pp)');ax.set_title(f'{ds}, 75% removal, {budget} epochs')
    axes[0,0].legend(fontsize=8);fig.suptitle('E3: signed contrasts by repair recipe; means and individual seeds')
    fig.tight_layout();fig.savefig(folder/'E3_recipe_signs.png',dpi=170);fig.savefig(folder/'E3_recipe_signs.pdf');plt.close(fig)
