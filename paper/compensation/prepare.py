"""Build the new draft's tables/figures from closed E0 metrics, with no inference."""
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from paper.verify_references import entries
from src.go_no_go_decision import evaluate as decision

os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

SEEDS=(2026,2027,2028)
DATASETS=('cifar','eurosat')
FRACTIONS=(.25,.5,.75)
METHODS=('C_none','C_bn','C_merge','GRAIL-dense','GRAIL+proj','C_feat','C_direct')
LABELS={'C_none':'Removal','C_bn':'BN only','C_merge':'One-source Q merge',
        'GRAIL-dense':'GRAIL dense','GRAIL+proj':'GRAIL + projection',
        'C_feat':'Q feature reconstruction','C_direct':'Direct Q output fit'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out=ROOT/'results/go_no_go';inputs={}
    def read(path):
        path=Path(path);inputs[path.relative_to(ROOT).as_posix()]=sha(path)
        return json.loads(path.read_text(encoding='utf-8-sig'))
    snapshot=read(out/'E0_COMPLETED.json');audit=read(out/'completion_audit_E0.json')
    assert audit['status']=='passed' and audit['checked_runs']==snapshot['runs']==378
    for path,expected in snapshot['completed_metric_sha256'].items():assert sha(out/path)==expected,path
    rows=[]
    for path in sorted((out/'E0').glob('*/seed_*/f_*/*/budget_*/result.json')):
        row=read(path);assert row['phase']=='E0' and not row['test_inference'] and row['final_epoch_primary']
        assert row['reload_exact'];rows.append(row)
    lookup={(r['dataset'],r['seed'],r['fraction'],r['method'],r['budget']):r for r in rows}
    assert len(lookup)==378
    for ds in DATASETS:
        for fraction in FRACTIONS:
            for method in METHODS:
                for budget in (0,1,3):
                    assert all((ds,s,fraction,method,budget) in lookup for s in SEEDS)
    config=read(ROOT/'configs/go_no_go_e0.json')
    assert decision(rows,config['thresholds'])['E0']==snapshot['E0_decision']
    ready=read(out/'readiness.json');checks=read(out/'additional_checks.json')
    assert ready['status']=='passed' and checks['status']=='passed'
    assert ready['official_grail_actual_fit']['maximum_relative_weight_difference']<1e-6
    parent=[]
    for ds in DATASETS:
        for seed in SEEDS:
            folder=ROOT/(('results/cifar_cnn' if seed==2026 else f'results/cnn_multiseed/seed_{seed}') if ds=='cifar' else f'results/eurosat_cnn/seed_{seed}')
            meta=read(folder/'quaternion/metrics.json')
            parent.append({'dataset':ds,'seed':seed,'parameters':meta['real_trainable_parameters'],
                           'validation':meta['selected_validation']})
    def items(ds,f,m,b):return [lookup[ds,s,f,m,b] for s in SEEDS]
    def avg(ds,f,m,b,key):return statistics.mean(r[key] for r in items(ds,f,m,b))
    def cell(ds,f,m,b):
        a=[100*r['validation_accuracy'] for r in items(ds,f,m,b)]
        return f'{statistics.mean(a):.2f}'+r'$\pm$'+f'{statistics.stdev(a):.2f}'
    tables=[]
    def table(caption,label,columns,header,body,wide=False):
        env='table*' if wide else 'table'
        tables.extend([f'\\begin{{{env}}}[t]',r'\centering\footnotesize',
            '\\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{'+columns+'}',
            r'\toprule',header+r' \\',r'\midrule',*[r+r' \\' for r in body],
            r'\bottomrule',r'\end{tabular}',f'\\end{{{env}}}',''])
    counts=[]
    for f in FRACTIONS:
        q=lookup['cifar',2026,f,'C_direct',0]['real_parameters'];d=lookup['cifar',2026,f,'GRAIL-dense',0]['real_parameters']
        widths=[round(w*(1-f)) for w in (8,16,32)];a,b,c=widths
        analytic=36*(a+a*a+a*b+b*b+b*c+c*c)+16*(a+b+c)+40*c+10
        assert q==analytic and all(r['parameters']==73898 for r in parent)
        assert all(lookup[ds,s,f,'C_direct',0]['real_parameters']==q for ds in DATASETS for s in SEEDS)
        counts.append({'fraction':f,'widths':widths,'quaternion_parameters':q,'dense_parameters':d,'saving_percent':100*(1-q/73898)})
    table('Actual whole-model real trainables. Each width is used by two convolutions; BN and the real readout are included. The uncompressed Q parent has 73,898 parameters in both datasets.',
        'tab:counts','rcrrr',r'Removed/site & Q widths & Compact Q & Saving & Dense ref.',
        [f"{100*r['fraction']:.0f}\\% & {','.join(map(str,r['widths']))} & {r['quaternion_parameters']:,} & {r['saving_percent']:.2f}\\% & {r['dense_parameters']:,}" for r in counts])
    for budget,name in ((0,'native'),(3,'repair')):
        body=[]
        for method in METHODS:
            body.append(LABELS[method]+' & '+' & '.join(cell(ds,f,method,budget) for ds in DATASETS for f in FRACTIONS))
        table(f'Validation accuracy (\\%), mean$\\pm$sample SD over three parent seeds, at {budget} repair epochs. Columns specify per-site whole-unit removal. GRAIL dense is an unequal-size reference (Table~\\ref{{tab:counts}}). All other rows share the same actual compact architecture.',
            'tab:'+name,'lrrrrrr',r'& \multicolumn{3}{c}{CIFAR-10} & \multicolumn{3}{c}{EuroSAT} \\ Method &25\%&50\%&75\%&25\%&50\%&75\%',body,True)
    primary=[]
    for ds in DATASETS:
        for budget in (0,1,3):
            diffs=[100*(lookup[ds,s,.5,'C_direct',budget]['validation_accuracy']-lookup[ds,s,.5,'GRAIL+proj',budget]['validation_accuracy']) for s in SEEDS]
            primary.append({'dataset':ds,'budget':budget,'paired_pp':diffs,'mean_pp':statistics.mean(diffs),'sample_sd_pp':statistics.stdev(diffs)})
    table('Paired direct-minus-projection accuracy differences at 50\\% removal/site. Positive values favor direct fitting. Each entry is one original parent, not an independent mask draw.',
        'tab:paired','lrrrrr',r'Dataset & Epochs &2026&2027&2028&Mean',
        [f"{r['dataset']} & {r['budget']} & "+' & '.join(f'{v:+.2f}' for v in r['paired_pp'])+f" & {r['mean_pp']:+.2f}" for r in primary])
    diagnostics=[]
    for ds in DATASETS:
        for f in FRACTIONS:
            diagnostics.append({'dataset':ds,'fraction':f,'mean_projected_away_fraction':avg(ds,f,'GRAIL+proj',0,'projected_away_energy'),
                'projected_CHECK_mse':avg(ds,f,'GRAIL+proj',0,'CHECK_reconstruction_error'),
                'direct_CHECK_mse':avg(ds,f,'C_direct',0,'CHECK_reconstruction_error')})
    (HERE/'results.tex').write_text('\n'.join(tables),encoding='utf-8')
    plt.rcParams.update({'font.family':'serif','font.size':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(7.05,3.5),sharex=True,sharey=True)
    for di,ds in enumerate(DATASETS):
        for fi,f in enumerate(FRACTIONS):
            ax=axes[di,fi]
            for method,color,style in [('C_direct','#146b3a','-'),('GRAIL+proj','#bd4c27','--'),('C_none','#555555',':')]:
                y=np.array([[100*lookup[ds,s,f,method,b]['validation_accuracy'] for b in (0,1,3)] for s in SEEDS])
                ax.plot((0,1,3),y.mean(0),style,color=color,label=LABELS[method],lw=1.4,marker='o',ms=3)
                for ys in y:ax.plot((0,1,3),ys,style,color=color,lw=.5,alpha=.3)
            ax.set_title(('CIFAR-10' if ds=='cifar' else 'EuroSAT')+f', {100*f:.0f}% removed/site')
            ax.set_xticks((0,1,3));ax.set_ylim(0,100);ax.grid(alpha=.2)
            if di==1:ax.set_xlabel('Separate repair budget (epochs)')
            if fi==0:ax.set_ylabel('Validation accuracy (%)')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.015),frameon=False)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(HERE/'repair.pdf',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.0,1.85));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    def box(x,y,w,h,label,face):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01',lw=.7,facecolor=face))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=8)
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,lw=.8))
    box(.01,.28,.18,.42,'Fixed retained\nwhole units\n+ unlabeled FIT','#f1f1f1')
    box(.26,.58,.22,.30,'Feature reconstruction\nthen dense merge','#fcece7')
    box(.56,.58,.19,.30,'Frobenius\nHamilton projection','#fcece7')
    box(.26,.08,.49,.30,'Direct Hamilton-constrained output fit\nOriginal teacher targets; actual compact inputs','#e4f2e9')
    box(.81,.28,.17,.42,'Same compact\nQ architecture\n+ matched repair','#f1f1f1')
    for a,b in [((.19,.60),(.26,.72)),((.48,.72),(.56,.72)),((.75,.72),(.81,.60)),((.19,.39),(.26,.23)),((.75,.23),(.81,.39))]:arrow(a,b)
    fig.tight_layout(pad=.2);fig.savefig(HERE/'concept.pdf',bbox_inches='tight');plt.close(fig)
    canonical=entries((ROOT/'references.bib').read_text(encoding='utf-8'))
    cited={k.strip() for group in re.findall(r'\\cite(?:\[[^\]]*\])?\{([^}]+)\}',(HERE/'main.tex').read_text()) for k in group.split(',')}
    assert cited<=set(canonical),cited-set(canonical)
    printed='\n\n'.join(re.sub(r'^\s*note\s*=.*\n','',canonical[k],flags=re.M).strip() for k in sorted(cited))+'\n'
    (HERE/'references.bib').write_text(printed,encoding='utf-8')
    inputs['references.bib']=sha(ROOT/'references.bib')
    inputs['paper/compensation/main.tex']=sha(HERE/'main.tex')
    inputs['paper/compensation/prepare.py']=sha(Path(__file__))
    evidence={'status':'completed_E0_only','E0_rows':len(rows),'sources_sha256':inputs,
        'generated_sha256':{p.name:sha(p) for p in [HERE/'results.tex',HERE/'references.bib',HERE/'concept.pdf',HERE/'repair.pdf']},
        'E0_gate':snapshot['E0_decision'],'paired_50_percent':primary,'counts':counts,'diagnostics':diagnostics,
        'parent_validation':parent,'citation_keys':sorted(cited),'test_inference':False,'new_forward_passes':0,
        'pending_work':['E1 selection','E2 longer adaptation and scratch','E3 LR schedule control'],
        'scientific_scope':'Sequential constrained output-fit pipeline versus fixed-parent feature merge/projection; not an isolated causal test of projection geometry.'}
    (HERE/'evidence.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    print('Prepared378closed E0 rows,',len(cited),'canonical citations; no inference. Parent mean accuracies:',
          {ds:statistics.mean(100*r['validation']['accuracy'] for r in parent if r['dataset']==ds) for ds in DATASETS})


if __name__=='__main__':main()
