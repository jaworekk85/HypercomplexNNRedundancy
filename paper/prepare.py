"""Build manuscript artifacts from completed audited tables; no model/data loading."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics as st
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))


def entries(text):
    """Split the canonical BibTeX database without modifying entry contents."""
    result = {}
    for chunk in re.split(r'(?=^@\w+\{)', text, flags=re.M):
        match = re.match(r'@\w+\{([^,]+),', chunk)
        if match:
            assert match[1] not in result, match[1]
            result[match[1]] = chunk.strip()
    return result

SEEDS = ('2026', '2027', '2028')
FRACTIONS = (.25, .5, .75)
DATASETS = ('cifar', 'eurosat')
INPUTS = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    path = ROOT / name
    INPUTS[name] = sha(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(name):
    path = ROOT / name
    INPUTS[name] = sha(path)
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def audited(folder, filename):
    audit = read(folder + '/completion_audit.json')
    assert audit['status'] == 'passed'
    data = rows(folder + '/' + filename)
    expected = audit.get('table_hashes', audit.get('tables_sha256', audit.get('tables', {})))[filename]
    assert INPUTS[folder + '/' + filename] == expected, filename
    return data


def values(data, **where):
    part = [r for r in data if r.get('seed') in SEEDS and all(
        float(r[k]) == v if isinstance(v, (int, float)) else r[k] == v
        for k, v in where.items())]
    assert len(part) == 3 and {r['seed'] for r in part} == set(SEEDS), where
    return [100 * float(r.get('accuracy', r.get('validation_accuracy'))) for r in sorted(part, key=lambda x:x['seed'])]


def main():
    d1 = audited('results/compensation_diagnostics', 'D1_zero_epoch.csv')
    b1 = audited('results/structure_repair_diagnostics', 'B1_structure.csv')
    b3 = audited('results/structure_repair_diagnostics', 'B3_repair.csv')
    a6 = audited('results/attribution_ablation', 'A6_readout_ablation.csv')
    parents = audited('results/attribution_ablation', 'A4_parents.csv')
    real = audited('results/real_valued_control', 'endpoints.csv')
    extension = audited('results/repair_replication', 'endpoints.csv')
    extension_report = read('results/repair_replication/reporting_audit.json')
    assert extension_report['status'] == 'passed'
    assert extension_report['table_hashes']['endpoints.csv'] == INPUTS['results/repair_replication/endpoints.csv']
    assert extension_report['completion_audit_sha256'] == INPUTS['results/repair_replication/completion_audit.json']
    e2 = rows('results/go_no_go/E2_COMPLETED.csv')
    archive = ROOT / 'results/go_no_go/E2_records.zip'
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read('__manifest__.json'))
        assert manifest['completion_audit']['status'] == 'passed'
        assert manifest['csv_sha256'] == INPUTS['results/go_no_go/E2_COMPLETED.csv']
        assert len(e2) == manifest['rows'] == 378
        for name, digest in manifest['files'].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest, name
    INPUTS[archive.relative_to(ROOT).as_posix()] = sha(archive)

    def zero(ds, f, method):
        if method in ('sequential_GRAIL+proj', 'output_fit_then_project'):
            return values(b1, dataset=ds, fraction=f, variant=method)
        return values(d1, dataset=ds, fraction=f, method=method)

    def repaired(ds, f, method):
        return values(e2, dataset=ds, fraction=f, method=method, budget=30,
                      selection='S1', repair_recipe='FT-low')

    macros = {}
    methods = ('C_none', 'GRAIL+proj', 'sequential_GRAIL+proj', 'output_fit_then_project', 'C_direct')
    lines = [r'\begin{table*}[t]', r'\centering\footnotesize',
        r'\caption{Accuracy before fine-tuning in quaternion CNN6 (\%): means across three independently trained starting networks. Removal is the fraction of quaternion units removed from each convolution; parameters count stored trainable real coefficients. Methods are defined in Table~\ref{tab:methods}. $\Delta$ is direct structured fit minus fit then project, in percentage points. All results use validation images.}',
        r'\label{tab:zero}', r'\begin{tabular}{llrrrrrrr}', r'\toprule',
        r'Dataset & \shortstack{Units\\removed} & Parameters & \shortstack{Removal\\only} & \shortstack{Reconstruct\\then project} & \shortstack{Sequential\\reconstruction} & \shortstack{Fit then\\project} & \shortstack{Direct\\structured fit} & $\Delta$ \\', r'\midrule']
    wins = 0
    for ds in DATASETS:
        for f, count in zip(FRACTIONS, (42034, 19098, 5090)):
            means = [st.mean(zero(ds, f, m)) for m in methods]
            delta = means[-1] - means[-2]
            wins += delta > 0
            label = 'CIFAR-10' if ds == 'cifar' else 'EuroSAT'
            lines.append(label + f' & {f:.0%}'.replace('%',r'\%') + f' & {count:,} & ' +
                         ' & '.join(f'{v:.2f}' for v in means) + f' & {delta:+.2f}' + r' \\')
            if f == .5:
                prefix = 'Cifar' if ds == 'cifar' else 'Euro'
                for m, tag in [('C_direct', 'Direct'), ('GRAIL+proj', 'Grail'), ('C_none', 'Removal')]:
                    macros[prefix + tag + 'Zero'] = f'{st.mean(zero(ds,f,m)):.2f}'
                    macros[prefix + tag + 'Thirty'] = f'{st.mean(repaired(ds,f,m)):.2f}'
                for budget, tag in [(0,'Zero'),(30,'Thirty')]:
                    macros[prefix+'Ablated'+tag]=f'{st.mean(values(a6,dataset=ds,fraction=f,budget=budget,method="direct_sites_0_4_plain_site_5")):.2f}'
                for m, tag in [('sequential_GRAIL+proj','Seq'), ('output_fit_then_project','OutProj')]:
                    macros[prefix + tag] = f'{st.mean(zero(ds,f,m)):.2f}'
                macros[prefix + 'Parent'] = f'{st.mean(values(parents,dataset=ds)):.2f}'
                macros[prefix + 'ZeroGain'] = f'{means[-1]-means[1]:.2f}'
                macros[prefix + 'LateLoss'] = f'{st.mean(repaired(ds,f,"GRAIL+proj"))-st.mean(repaired(ds,f,"C_direct")):.2f}'
                macros[prefix+'RemovalDeficit']=f'{st.mean(repaired(ds,f,"C_none"))-st.mean(repaired(ds,f,"C_direct")):.2f}'
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table*}','']
    (HERE/'results.tex').write_text('\n'.join(lines),encoding='utf-8')
    macros['StructureWins'] = str(wins)
    head_gains=[]; bn_gains=[]
    for ds in DATASETS:
        for f in (.5,.75):
            base=st.mean(repaired(ds,f,'C_direct'))
            head_gains.append(st.mean(values(a6,dataset=ds,fraction=f,budget=30,method='direct_sites_0_4_plain_site_5'))-base)
            bn_gains.append(st.mean(values(b3,dataset=ds,fraction=f,budget=30,method='C_direct',recipe='frozen_BN'))-base)
    for name, series in [('Head',head_gains),('BN',bn_gains)]:
        macros[name+'Min']=f'{min(series):.2f}';macros[name+'Max']=f'{max(series):.2f}'
    for ds in DATASETS:
        for budget,tag in [(0,'Zero'),(30,'Thirty')]:
            for m,name in [('sequential_dense_direct','Direct'),('official_GRAIL','Grail')]:
                macros[('RealCifar' if ds=='cifar' else 'RealEuro')+name+tag]=f'{st.mean(values(real,dataset=ds,Q_equivalent_removal=.5,method=m,budget=budget,BN_recipe="normal_BN")):.2f}'
    resnet_evidence=[]
    for method,tag in [('C_none','Removal'),('GRAIL+proj','Grail'),('C_direct','Direct'),('A6','Ablated')]:
        for budget,endpoint in [(0,'Zero'),(30,'Thirty')]:
            series=values(extension,family='QResNet20',dataset='cifar',method=method,budget=budget)
            macros['Resnet'+tag+endpoint]=f'{st.mean(series):.2f}'
            macros['Resnet'+tag+endpoint+'SD']=f'{st.stdev(series):.2f}'
            resnet_evidence.append({'method':method,'budget':budget,'accuracy_per_seed_pct':series,
                'mean_pct':st.mean(series),'sd_pp':st.stdev(series)})
    native=[r for r in extension if r['family']=='QResNet20' and r['budget']=='0']
    assert len(native)==12 and {int(r['real_parameters']) for r in native}=={137290}
    assert {int(r['parent_parameters']) for r in native}=={271594}
    macros['ResnetParentParams']=f'{int(native[0]["parent_parameters"]):,}'
    macros['ResnetCompactParams']=f'{int(native[0]["real_parameters"]):,}'
    macros['ResnetSaving']=f'{100*(1-int(native[0]["real_parameters"])/int(native[0]["parent_parameters"])):.2f}'
    direct_final=values(extension,family='QResNet20',dataset='cifar',method='C_direct',budget=30)
    removal_final=values(extension,family='QResNet20',dataset='cifar',method='C_none',budget=30)
    macros['ResnetBelowRemovalSeeds']=str(sum(d<n for d,n in zip(direct_final,removal_final)))
    macros['ResnetRemovalDeficit']=f'{st.mean(n-d for d,n in zip(direct_final,removal_final)):.2f}'
    macros['ResnetPairedGapSD']=f'{st.stdev(n-d for d,n in zip(direct_final,removal_final)):.2f}'
    macros['AblatedStrongCifarDeficit']=f'{st.mean(repaired("cifar",.75,"C_none"))-st.mean(values(a6,dataset="cifar",fraction=.75,budget=30,method="direct_sites_0_4_plain_site_5")):.2f}'
    for ds in DATASETS:
        for budget,tag in [(0,'Zero'),(30,'Thirty')]:
            series=values(extension,family='real_CNN6',dataset=ds,method='A6',budget=budget)
            macros[('RealCifar' if ds=='cifar' else 'RealEuro')+'Ablated'+tag]=f'{st.mean(series):.2f}'
    a6_screen=[]
    for ds in DATASETS:
        for family in ('QNN','real_CNN6'):
            if family=='QNN':
                pair=[values(a6,dataset=ds,fraction=.5,budget=b,method='direct_sites_0_4_plain_site_5') for b in (0,30)]
                baseline=[zero(ds,.5,'C_none'),repaired(ds,.5,'C_none')]
            else:
                pair=[values(extension,family=family,dataset=ds,method='A6',budget=b) for b in (0,30)]
                baseline=[values(extension,family=family,dataset=ds,method='C_none',budget=b) for b in (0,30)]
            a6_screen.append({'family':family,'dataset':ds,'difference_0_pp':st.mean(pair[0])-st.mean(baseline[0]),
                'difference_30_pp':st.mean(pair[1])-st.mean(baseline[1])})
    a6_screen.append({'family':'QResNet20','dataset':'cifar',
        'difference_0_pp':st.mean(values(extension,family='QResNet20',dataset='cifar',method='A6',budget=0))-st.mean(values(extension,family='QResNet20',dataset='cifar',method='C_none',budget=0)),
        'difference_30_pp':st.mean(values(extension,family='QResNet20',dataset='cifar',method='A6',budget=30))-st.mean(removal_final)})
    assert len(a6_screen)==5 and all(r['difference_0_pp']>0 and r['difference_30_pp']>-1 for r in a6_screen)
    (HERE/'numbers.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items())+'\n',encoding='utf-8')

    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(7.1,3.55),sharex=True,sharey='row',layout='constrained')
    colors={'direct':'#b84032','grail':'#2166ac','none':'#777777'}
    for i,ds in enumerate(DATASETS):
        for j,family in enumerate(('QNN','Real CNN')):
            ax=axes[i,j]
            for key,method,label in [('direct','C_direct','Direct fit'),('grail','GRAIL+proj','Reconstruct then project' if family=='QNN' else 'Reconstruction (GRAIL)'),('none','C_none','Removal only')]:
                if family=='QNN': series=[zero(ds,.5,method),repaired(ds,.5,method)]
                else:
                    m={'C_direct':'sequential_dense_direct','GRAIL+proj':'official_GRAIL','C_none':'C_none'}[method]
                    series=[values(real,dataset=ds,Q_equivalent_removal=.5,method=m,budget=b,BN_recipe='normal_BN') for b in (0,30)]
                ax.errorbar([0,30],[st.mean(s) for s in series],yerr=[st.stdev(s) for s in series],
                    color=colors[key],marker='o',capsize=3,linewidth=1.5,label=label)
            ax.set_title(('CIFAR-10' if ds=='cifar' else 'EuroSAT')+' / '+('Quaternion CNN6' if family=='QNN' else 'Real CNN6'),fontsize=9)
            ax.set_xticks([0,30],['0','30']);ax.set_xlim(-2,32);ax.grid(alpha=.2)
            if j==0:ax.set_ylabel('Validation accuracy (%)')
            if i==1:ax.set_xlabel('Fine-tuning epochs')
            if i==0:ax.legend(fontsize=7,loc='lower right')
    fig.savefig(HERE/'ranking.pdf',metadata={'Creator':'Audited table postprocessing','CreationDate':None,'ModDate':None});plt.close(fig)

    # A method is eligible only when BOTH native and repaired records were audited.
    # B1a has no repaired endpoint; real A6 comes from the audited extension.
    point_records=[]
    figure_methods=[
        ('C_none','Removal only','#777777','s'),
        ('GRAIL+proj','Reconstruction','#2166ac','o'),
        ('sequential_GRAIL+proj','Sequential reconstruction','#7851a9','^'),
        ('C_direct','Direct fit','#b84032','X'),
        ('A6','Keep classifier (A6)','#19846b','D')]
    fig,axes=plt.subplots(2,2,figsize=(7.1,3.8),sharex=True,sharey='row',layout='constrained')
    for i,ds in enumerate(DATASETS):
        for j,family in enumerate(('QNN','Real CNN')):
            ax=axes[i,j]
            for method,label,color,marker in figure_methods:
                if family=='QNN':
                    if method=='A6':
                        pair=[values(a6,dataset=ds,fraction=.5,budget=b,method='direct_sites_0_4_plain_site_5') for b in (0,30)]
                    elif method=='sequential_GRAIL+proj':
                        pair=[zero(ds,.5,method),values(b3,dataset=ds,fraction=.5,budget=30,method=method,recipe='normal_BN')]
                    else:pair=[zero(ds,.5,method),repaired(ds,.5,method)]
                else:
                    if method=='A6':
                        pair=[values(extension,family='real_CNN6',dataset=ds,method='A6',budget=b) for b in (0,30)]
                    else:
                        name={'C_none':'C_none','GRAIL+proj':'official_GRAIL',
                            'sequential_GRAIL+proj':'sequential_GRAIL','C_direct':'sequential_dense_direct'}[method]
                        pair=[values(real,dataset=ds,Q_equivalent_removal=.5,method=name,budget=b,BN_recipe='normal_BN') for b in (0,30)]
                x,y=map(st.mean,pair);sx,sy=map(st.stdev,pair)
                ax.errorbar(x,y,xerr=sx,yerr=sy,fmt=marker,color=color,
                    capsize=3,markersize=5.5,label=label,linewidth=1.1)
                if method=='C_none':ax.axhline(y,color=color,alpha=.4,linestyle='--',linewidth=.8)
                point_records.append({'dataset':ds,'family':family,'method':method,
                    'seeds':list(SEEDS),'accuracy_0_per_seed_pct':pair[0],
                    'accuracy_30_per_seed_pct':pair[1],'mean_0_pct':x,'mean_30_pct':y,
                    'sd_0_pp':sx,'sd_30_pp':sy,'actual_real_parameters':19098})
            ax.set_title(('CIFAR-10' if ds=='cifar' else 'EuroSAT')+' / '+('Quaternion CNN6' if family=='QNN' else 'Real CNN6'),fontsize=9)
            ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.grid(alpha=.18)
            if j==0:ax.set_ylabel('After 30 epochs\naccuracy (%)')
            if i==1:ax.set_xlabel('Accuracy before fine-tuning (%)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=3,fontsize=7.5)
    fig.savefig(HERE/'two_endpoints.pdf',metadata={'Creator':'Audited endpoint-table postprocessing','CreationDate':None,'ModDate':None});plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.1,1.85));ax.axis('off');ax.set_xlim(0,10);ax.set_ylim(-.6,3)
    def box(x,y,w,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,.72,boxstyle='round,pad=0.07',facecolor=color,edgecolor='#555555',linewidth=.8))
        ax.text(x+w/2,y+.36,text,ha='center',va='center',fontsize=8)
    box(.08,1.1,1.6,'Retained groups\nof four channels','#eeeeee')
    box(2.2,1.95,2.1,'Reconstruct features\nupdate next layer','#e7eff8')
    box(5.0,1.95,1.85,'Enforce quaternion\nweight pattern','#e7eff8')
    box(2.2,.15,4.45,'Fit outputs of next layer\nwith quaternion constraints','#f8e6e2')
    box(7.5,1.1,2.2,'Same smaller network\nbefore / after tuning','#eeeeee')
    for x0,y0,x1,y1 in [(1.75,1.46,2.15,2.3),(1.75,1.46,2.15,.51),(4.38,2.3,4.92,2.3),(6.73,2.3,7.44,1.46),(6.73,.51,7.44,1.46)]:
        ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops={'arrowstyle':'->','color':'#444444','linewidth':1})
    ax.text(5,-.35,'Sequential fitting uses features from already compressed layers',ha='center',fontsize=7.5)
    fig.savefig(HERE/'concept.pdf',bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)

    canonical=entries((ROOT/'references.bib').read_text(encoding='utf-8'))
    source=(HERE/'main.tex').read_text(encoding='utf-8')
    cited={k.strip() for group in re.findall(r'\\cite(?:\[[^\]]*\])?\{([^}]+)\}',source) for k in group.split(',')}
    assert cited<=set(canonical),cited-set(canonical)
    (HERE/'references.bib').write_text('\n\n'.join(re.sub(r'^\s*note\s*=.*\n','',canonical[k],flags=re.M) for k in sorted(cited))+'\n',encoding='utf-8')
    evidence={'status':'passed','scientific_status':'exploratory validation; confirmatory section TBD',
        'new_model_forward_passes':0,'protected_dataset_access':False,'inputs_sha256':INPUTS,
        'citation_keys':sorted(cited),'canonical_bibliography_sha256':sha(ROOT/'references.bib'),
        'macros':macros,'structure_positive_setting_means':wins,
        'two_endpoint_points':point_records,
        'resnet_replication':resnet_evidence,
        'A6_half_removal_descriptive_screen':a6_screen,
        'two_endpoint_scope':{'QNN_methods':5,'real_methods':5,'real_A6_available':True,
            'B1a_repaired_available':False,'error_bars':'sample SD across three paired parent seeds, not confidence intervals'},
        'generated_sha256':{name:sha(HERE/name) for name in ['results.tex','numbers.tex','concept.pdf','ranking.pdf','two_endpoints.pdf','references.bib']},
        'source_sha256':sha(Path(__file__)),'literature_sha256':sha(HERE/'literature.json')}
    (HERE/'evidence.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    print('Verified audited inputs; generated native table, paired endpoint figure and canonical citations. No inference.')


if __name__=='__main__':main()
