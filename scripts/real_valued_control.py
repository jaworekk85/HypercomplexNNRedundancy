"""Preregistered real-valued CNN6 counterpart at exact QNN compact budgets."""
import argparse
from copy import deepcopy
import gc
import itertools
import json
import os
from pathlib import Path
import statistics
import time
import zipfile

import numpy as np
import torch

from scripts.compensation_diagnostics import ROOT,OLD,read,write,now,table,awake,native_path
from scripts.go_no_go_e0 import source,cache_data
from scripts.cifar_grouping_severity import local_sources
from scripts.run_activation_queue import lock
from scripts.structure_repair_diagnostics import pin as pin_previous
from scripts.attribution_ablation import mean_rows
from src.real_valued_control import (make_real,matched_widths,masks_for_widths,fit_real,
    reversal,rank_correlation,midranks)
from src.compression import multilayer as old
from src.go_no_go_compensation import parent_bank,plain,reconstruction,verify_official
from src.attribution_ablation import input_bank
from src.cnn_training import evaluate,seed_everything,first_update_audit,prepare_batch
from src.go_no_go_training import repair
from src.structure_repair_diagnostics import repair_frozen_bn,bn_buffers,assert_bn_fixed
from src.go_no_go_data import test_guard
from src.go_no_go_resilient_io import sharing_retry
from src.trainable_map_repair import atomic_save
from src.data.cifar_cached import file_sha256

CONFIG='configs/real_valued_control.json'


def parent_real(ds,seed,device):
    folder,config=source(ds,seed)
    model=make_real(ds,config).to(device)
    model.load_state_dict(torch.load(folder/'real/model.pt',map_location=device,weights_only=True)['model'])
    return model.eval()


def layout(parent,ds,fraction,target,config):
    source_widths=tuple(old.units(parent,s) for s in old.sites(parent))
    if source_widths!=(16,16,32,32,64,64):raise AssertionError('Unexpected real parent widths')
    widths=matched_widths(source_widths,3 if ds=='cifar' else 4,fraction,target,config['width_search_radius'])
    masks=masks_for_widths(parent,widths)
    return widths,masks


def pin(config,freeze=False):
    previous=pin_previous(read(ROOT/'configs/structure_repair_diagnostics.json'))
    names=local_sources([CONFIG,'scripts/real_valued_control.py','src/real_valued_control.py','tests_torch/test_real_valued_control.py'])
    sources={**previous['source_hashes'],**{p:file_sha256(ROOT/p) for p in names}}
    doc='results/real_valued_control/PROTOCOL.md';sources[doc]=file_sha256(ROOT/doc)
    inputs=dict(previous['input_hashes'])
    for ds in config['datasets']:
        for seed in config['seeds']:
            folder,_=source(ds,seed)
            for name in ['summary.json','real/model.pt','real/metrics.json','data.json','split_indices.npz']:
                path=folder/name;inputs[path.relative_to(ROOT).as_posix()]=file_sha256(path)
            for fraction,target in zip(config['Q_equivalent_removal'],config['target_real_parameters']):
                path=native_path(OLD,ds,seed,fraction,'C_none')/'native.json'
                if read(path)['counts']['real_parameters']!=target:raise AssertionError('QNN budget reference changed')
                inputs[path.relative_to(ROOT).as_posix()]=file_sha256(path)
    definition={'config':config,'source_hashes':sources,'input_hashes':inputs,'environment':previous['environment'],
        'previous_protocol_sha256':file_sha256(ROOT/'results/structure_repair_diagnostics/protocol.json'),
        'scientific_test_access':False,'confirmatory_runs_authorized':False}
    path=ROOT/config['output']/'protocol.json'
    if path.exists() and read(path)!=definition:raise ValueError('Frozen real-control definition drift')
    if freeze and not path.exists():write(path,definition)
    return definition


class Worker:
    def __init__(self,config):
        self.config=config;self.out=ROOT/config['output'];self.started=time.perf_counter()
        path=self.out/'compute_usage.json';self.previous=read(path)['allocated_seconds'] if path.exists() else 0.

    def state(self,**fields):
        if (self.out/'STOP').exists():raise InterruptedError('Real-control STOP requested')
        write(self.out/'compute_usage.json',{'allocated_seconds':self.previous+time.perf_counter()-self.started,
            'updated_utc':now(),'note':'Allocated session wall time; excludes pauses, not integrated utilization'})
        write(self.out/'state.json',{'status':'running','pid':os.getpid(),'updated_utc':now(),**fields})

    def score(self,model,parent,masks,bank,tensors,labels,mean,std,path,fields):
        score,logits=evaluate(model,tensors['validation'],labels['validation'],mean,std,self.config['validation_batch_size'])
        errors=reconstruction(model,parent,masks,bank,tensors,mean,std,self.config['fit_batch_size'])
        actual=sum(p.numel() for p in model.parameters())
        if actual!=fields['target_real_parameters']:raise AssertionError('Physical real parameter budget mismatch')
        atomic_save({'model':{k:v.cpu() for k,v in model.state_dict().items()}},path/'model.pt')
        atomic_save({'logits':torch.from_numpy(logits),'labels':labels['validation'].cpu()},path/'validation_logits.pt')
        reload=deepcopy(model)
        reload.load_state_dict(torch.load(path/'model.pt',map_location=self.config['device'],weights_only=True)['model'])
        _,z=evaluate(reload,tensors['validation'],labels['validation'],mean,std,self.config['validation_batch_size'])
        if not np.array_equal(logits,z):raise AssertionError('Real-control serialization changed logits')
        row={**fields,'accuracy':score['accuracy'],'ce':score['cross_entropy'],'CHECK_mse':errors['pooled_mse'],
            'CHECK_per_site':errors['per_site'],'real_parameters':actual,'scalar_widths':[old.units(model,s) for s in old.sites(model)],
            'checkpoint_sha256':file_sha256(path/'model.pt'),'logits_sha256':file_sha256(path/'validation_logits.pt'),
            'artifact_path':path.relative_to(ROOT).as_posix(),'reload_exact':True,'test_access':False}
        write(path/'result.json',row);return row

    def parent_metrics(self,ds,seed,parent,tensors,labels,mean,std):
        path=self.out/'runs'/ds/str(seed)/'parent.json'
        if path.exists():return
        score,_=evaluate(parent,tensors['validation'],labels['validation'],mean,std,self.config['validation_batch_size'])
        write(path,{'dataset':ds,'seed':seed,'accuracy':score['accuracy'],'ce':score['cross_entropy'],
            'real_parameters':sum(p.numel() for p in parent.parameters()),'input_channels':parent.blocks[0][0].in_channels,'test_access':False})

    def condition(self,ds,seed,fraction,target,parent,bank,inputs,tensors,labels,mean,std,native_only=False):
        widths,masks=layout(parent,ds,fraction,target,self.config)
        for method in self.config['methods']:
            base=self.out/'runs'/ds/str(seed)/str(target)/method
            native=base/'native'
            if not (native/'result.json').exists():
                self.state(stage='native_fit',dataset=ds,seed=seed,Q_equivalent_removal=fraction,target=target,method=method)
                model,audit=fit_real(parent,masks,bank,inputs,tensors,mean,std,method,self.config['alpha'],self.config['fit_batch_size'])
                self.score(model,parent,masks,bank,tensors,labels,mean,std,native,
                    {'dataset':ds,'seed':seed,'Q_equivalent_removal':fraction,'target_real_parameters':target,
                     'method':method,'budget':0,'BN_recipe':'shared_native','fit_audit':audit,'masks':masks,
                     'actual_scalar_removal':[1-w/old.units(parent,s) for w,s in zip(widths,old.sites(parent))]})
            native_row=read(native/'result.json')
            if file_sha256(native/'model.pt')!=native_row['checkpoint_sha256']:raise AssertionError('Native real checkpoint changed')
            for recipe_name in self.config['BN_recipes']:
                zero=base/recipe_name/'0'/'result.json'
                if not zero.exists():write(zero,{**native_row,'BN_recipe':recipe_name,'shared_native_artifact':True})
                if native_only:continue
                path=base/recipe_name/'30'
                if (path/'result.json').exists():continue
                self.state(stage='repair',dataset=ds,seed=seed,Q_equivalent_removal=fraction,target=target,
                    method=method,budget=30,BN_recipe=recipe_name)
                model=plain(parent,masks)
                model.load_state_dict(torch.load(native/'model.pt',map_location=self.config['device'],weights_only=True)['model'])
                before=bn_buffers(model)
                recipe={**read(ROOT/'configs/go_no_go_e0.json')['repair'],'epochs':30}
                frozen=recipe_name=='frozen_BN'
                if frozen:recipe['frozen_bn_running_stats']=True
                def progress(row,counts):
                    self.state(stage='repair',dataset=ds,seed=seed,Q_equivalent_removal=fraction,target=target,
                        method=method,budget=30,BN_recipe=recipe_name,epoch=row['epoch'])
                    print(f'REAL {ds} seed{seed} P{target} {method} {recipe_name}: {row["epoch"]}/30',flush=True)
                loop=repair_frozen_bn if frozen else repair
                model,history,counts,done=loop(model,tensors,labels,mean,std,recipe,seed,path/'last.pt',self.out/'STOP',progress)
                if not done:raise InterruptedError('Real-control paused; completed epoch retained')
                if frozen:assert_bn_fixed(model,before)
                self.score(model,parent,masks,bank,tensors,labels,mean,std,path,
                    {'dataset':ds,'seed':seed,'Q_equivalent_removal':fraction,'target_real_parameters':target,
                     'method':method,'budget':30,'BN_recipe':recipe_name,'history':history,'optimizer_counts':counts,
                     'BN_buffers_fixed_verified':frozen,'BN_affine_trainable':True,'shared_native_artifact':False})
                self.export();del model
            self.export()

    def export(self):
        records=[read(p) for p in sorted((self.out/'runs').glob('*/*/*/*/*/*/result.json'))]
        scalar=lambda row:{k:v for k,v in row.items() if not isinstance(v,(dict,list))}
        keys=['dataset','Q_equivalent_removal','target_real_parameters','method','budget','BN_recipe']
        means=mean_rows(records,keys,['accuracy','ce','CHECK_mse','real_parameters'])
        table(self.out/'endpoints.csv',[scalar(r) for r in records]+means)
        parents=[read(p) for p in sorted((self.out/'runs').glob('*/*/parent.json'))]
        table(self.out/'parents.csv',parents+mean_rows(parents,['dataset'],['accuracy','ce','real_parameters']))
        pair_rows=[];correlations=[];rank_rows=[]
        groups=sorted({(r['dataset'],r['seed'],r['Q_equivalent_removal'],r['BN_recipe']) for r in records})
        primary=tuple(self.config['primary_diagnostic_pair']);pair_list=[primary]+[p for p in itertools.combinations(self.config['methods'],2) if set(p)!=set(primary)]
        for ds,seed,fraction,recipe in groups:
            part=[r for r in records if (r['dataset'],r['seed'],r['Q_equivalent_removal'],r['BN_recipe'])==(ds,seed,fraction,recipe)]
            if len(part)!=8:continue
            acc={(r['method'],r['budget']):r['accuracy'] for r in part}
            initial=[acc[m,0] for m in self.config['methods']];final=[acc[m,30] for m in self.config['methods']]
            common={'dataset':ds,'seed':seed,'Q_equivalent_removal':fraction,'BN_recipe':recipe}
            correlations.append({**common,'spearman_0_vs_30':rank_correlation(initial,final)})
            ranks0,ranks30=midranks(initial),midranks(final)
            for i,method in enumerate(self.config['methods']):
                rank_rows.append({**common,'method':method,'accuracy_0':initial[i],'accuracy_30':final[i],
                    'rank_0':5-ranks0[i],'rank_30':5-ranks30[i]})
            for left,right in pair_list:
                pair_rows.append({**common,'left':left,'right':right,'primary_pair':(left,right)==primary,
                    **reversal(acc[left,0],acc[right,0],acc[left,30],acc[right,30])})
        pair_means=mean_rows(pair_rows,['dataset','Q_equivalent_removal','BN_recipe','left','right','primary_pair'],
            ['difference_0_pp','difference_30_pp','positive_then_negative','negative_then_positive','strict_rank_reversal'])
        # Fractions are displayed alongside exact seed counts, not as independent repetitions.
        for r in pair_means:
            for name in ['positive_then_negative','negative_then_positive','strict_rank_reversal']:
                r[name+'_seeds']=round(3*r[name])
        table(self.out/'paired_reversals.csv',pair_rows+pair_means)
        corr_means=[]
        for key in sorted({(r['dataset'],r['Q_equivalent_removal'],r['BN_recipe']) for r in correlations}):
            part=[r for r in correlations if (r['dataset'],r['Q_equivalent_removal'],r['BN_recipe'])==key]
            if len(part)!=3:continue
            defined=[r['spearman_0_vs_30'] for r in part if r['spearman_0_vs_30'] is not None]
            corr_means.append({'dataset':key[0],'Q_equivalent_removal':key[1],'BN_recipe':key[2],'seed':'mean',
                'spearman_0_vs_30':statistics.fmean(defined) if len(defined)==3 else None,'defined_seeds':len(defined)})
        table(self.out/'rank_correlations.csv',correlations+corr_means)
        rank_means=[]
        for ds,fraction,recipe in sorted({(r['dataset'],r['Q_equivalent_removal'],r['BN_recipe']) for r in means}):
            part=[r for r in means if (r['dataset'],r['Q_equivalent_removal'],r['BN_recipe'])==(ds,fraction,recipe)]
            if len(part)!=8:continue
            acc={(r['method'],r['budget']):r['accuracy'] for r in part}
            aa=[acc[m,0] for m in self.config['methods']];bb=[acc[m,30] for m in self.config['methods']]
            for i,m in enumerate(self.config['methods']):
                rank_means.append({'dataset':ds,'seed':'rank_of_mean','Q_equivalent_removal':fraction,'BN_recipe':recipe,
                    'method':m,'accuracy_0':aa[i],'accuracy_30':bb[i],'rank_0':5-midranks(aa)[i],'rank_30':5-midranks(bb)[i]})
        table(self.out/'method_ranks.csv',rank_rows+rank_means)
        native=list((self.out/'runs').glob('*/*/*/*/native/result.json'))
        progress={'native_conditions':len(native),'native_expected':72,'endpoint_rows':len(records),'endpoints_expected':288,
            'repair_trajectories':sum(r['budget']==30 for r in records),'repair_expected':144,
            'updated_utc':now(),'test_access':False,'confirmatory_runs_authorized':False}
        write(self.out/'progress.json',progress);self.report(means,pair_means,progress)

    def report(self,means,pairs,progress):
        lines=['# Real-valued CNN6 control','',
            '## Hypotheses and fixed definitions','',
            '[Preregistered protocol](PROTOCOL.md). Exploratory validation only; no new test access or confirmatory runs.',
            'Analysis-paper thesis: zero-shot recovery and fixed-budget repairability are distinct; inverse ordering is tested rather than assumed.',
            'Exact compact trainable parameter counts match QNN budgets; scalar widths/removal fractions differ and are reported.',
            'Normal/frozen BN share the same native0epoch artifacts. This is a real counterpart control, not an algebra-only causal comparison.',
            'Repairability means final30epoch accuracy; correlation with gain A30-A0 is not used as primary evidence.','',
            '## Measurements','',json.dumps(progress,sort_keys=True),'',
            '[Parent validation metrics](parents.csv), [all endpoints with CE/CHECK errors](endpoints.csv), [all paired reversals](paired_reversals.csv), '
            '[per-seed Spearman correlations](rank_correlations.csv), [method rankings](method_ranks.csv).','',
            '### Three-seed mean accuracy: before -> after30epochs','',
            '| Dataset | QNN-equivalent removal | Params | BN | Removal | Official GRAIL | Sequential GRAIL | Sequential direct |',
            '|---|---:|---:|---|---:|---:|---:|---:|']
        for ds in self.config['datasets']:
            for fraction,target in zip(self.config['Q_equivalent_removal'],self.config['target_real_parameters']):
                for recipe in self.config['BN_recipes']:
                    values=[]
                    for method in self.config['methods']:
                        data=[r for r in means if (r['dataset'],r['Q_equivalent_removal'],r['method'],r['BN_recipe'])==(ds,fraction,method,recipe)]
                        indexed={r['budget']:r for r in data}
                        values.append('pending' if set(indexed)!={0,30} else f'{100*indexed[0]["accuracy"]:.2f} -> {100*indexed[30]["accuracy"]:.2f}')
                    lines.append(f'| {ds} | {100*fraction:.0f}% | {target} | {recipe} | '+' | '.join(values)+' |')
        lines+=['','### Primary diagnostic pair: sequential direct minus official GRAIL','',
            '| Dataset | QNN-equivalent removal | BN | Difference0 (pp) | Difference30 (pp) | Direct-to-GRAIL reversals | Opposite reversals |',
            '|---|---:|---|---:|---:|---:|---:|']
        for r in pairs:
            if not r['primary_pair']:continue
            lines.append(f'| {r["dataset"]} | {100*r["Q_equivalent_removal"]:.0f}% | {r["BN_recipe"]} | '
                f'{r["difference_0_pp"]:+.2f} | {r["difference_30_pp"]:+.2f} | {r["positive_then_negative_seeds"]}/3 | {r["negative_then_positive_seeds"]}/3 |')
        lines+=['','## Interpretation and limitations','',
            'Report all signs, ties and undefined rank correlations. Three explored parent seeds do not establish a confirmatory claim.',
            'GRAIL reconstructs activations with a zero-centered map ridge; direct fitting regularizes consumers around nonsequential GRAIL.',
            'Exact compact parameter counts do not equal identical feature widths or identical parent training trajectories.',
            'Earlier studies used official tests. No new test inference or method/recipe selection occurs here.','',
            '## Next step awaiting separate approval','',
            'After this comparison, propose ONE primary confirmatory hypothesis with about10new parent seeds per dataset, '
            'untouched CIFAR-10.1 plus one unused dataset, and paired bootstrap CIs. No confirmatory training/evaluation is authorized.','']
        (self.out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

    def finalize(self):
        self.export();progress=read(self.out/'progress.json')
        if (progress['native_conditions'],progress['endpoint_rows'],progress['repair_trajectories'])!=(72,288,144):raise AssertionError('Incomplete real control')
        definition=pin(self.config);checks=0
        for p in (self.out/'runs').glob('*/*/*/*/*/*/result.json'):
            r=read(p);folder=ROOT/r['artifact_path']
            for filename,key in [('model.pt','checkpoint_sha256'),('validation_logits.pt','logits_sha256')]:
                if file_sha256(folder/filename)!=r[key]:raise AssertionError('Real control artifact changed')
                checks+=1
        paths=sorted((self.out/'runs').rglob('*.json'));manifest={p.relative_to(self.out).as_posix():file_sha256(p) for p in paths}
        temporary=self.out/'records.zip.tmp'
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
            for p in paths:bundle.write(p,p.relative_to(self.out).as_posix())
            bundle.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
        with zipfile.ZipFile(temporary) as bundle:
            if bundle.testzip() is not None:raise AssertionError('Real metadata archive CRC failed')
            import hashlib
            for name,value in manifest.items():
                if hashlib.sha256(bundle.read(name)).hexdigest()!=value:raise AssertionError('Real metadata archive bytes changed')
        temporary.replace(self.out/'records.zip')
        write(self.out/'completion_audit.json',{'status':'passed',**progress,'artifact_checks':checks,
            'source_checks':len(definition['source_hashes']),'input_checks':len(definition['input_hashes']),
            'table_hashes':{p.name:file_sha256(p) for p in sorted(self.out.glob('*.csv'))},
            'metadata_records':len(paths),'metadata_archive_sha256':file_sha256(self.out/'records.zip'),'completed_utc':now()})


def prepare(config):
    with lock('compression_curve_runner.lock'),test_guard():
        definition=pin(config,True);checks=[];official=[];width_rows=[]
        for ds in config['datasets']:
            tensors,labels,mean,std=cache_data(ds,config['device'])
            for seed in config['seeds']:
                seed_everything(seed);parent=parent_real(ds,seed,config['device'])
                probe=deepcopy(parent)
                audit=first_update_audit(probe,prepare_batch(tensors['train'][:16],mean,std),labels['train'][:16],
                    torch.optim.SGD(probe.parameters(),lr=.001))
                checks.append({'dataset':ds,'seed':seed,**audit,'quaternion_layers_present':0})
                bank=parent_bank(parent,tensors,mean,std,config['fit_batch_size'],splits=('fit',))
                for fraction,target in zip(config['Q_equivalent_removal'],config['target_real_parameters']):
                    widths,masks=layout(parent,ds,fraction,target,config)
                    compact=plain(parent,masks)
                    if sum(p.numel() for p in compact.parameters())!=target:raise AssertionError('Actual real budget mismatch')
                    official.append({'dataset':ds,'seed':seed,'target':target,**verify_official(parent,masks,bank,config['alpha'])})
                    if seed==config['seeds'][0]:width_rows.append({'dataset':ds,'Q_equivalent_removal':fraction,'real_parameters':target,'scalar_widths':','.join(map(str,widths))})
                del parent,probe,bank;gc.collect();torch.cuda.empty_cache()
            del tensors,labels,mean,std;gc.collect();torch.cuda.empty_cache()
        out=ROOT/config['output'];table(out/'budget_layouts.csv',width_rows)
        write(out/'readiness.json',{'status':'passed','tracking_checks':checks,'official_class_checks':official,
            'source_count':len(definition['source_hashes']),'created_utc':now(),'scientific_results_started':False})


def run(config):
    out=ROOT/config['output']
    with lock('compression_curve_runner.lock'),test_guard(),awake(),sharing_retry(out):
        pin(config)
        if not (out/'protocol.json').exists() or read(out/'readiness.json')['status']!='passed':raise RuntimeError('Prepare first')
        worker=Worker(config)
        try:
            for phase in ['native','repair']:
                for ds in config['datasets']:
                    tensors,labels,mean,std=cache_data(ds,config['device'])
                    for seed in config['seeds']:
                        worker.state(stage='load_parent',phase=phase,dataset=ds,seed=seed);seed_everything(seed)
                        parent=parent_real(ds,seed,config['device']);worker.parent_metrics(ds,seed,parent,tensors,labels,mean,std)
                        splits=('fit','check_calibration') if phase=='native' else ('check_calibration',)
                        bank=parent_bank(parent,tensors,mean,std,config['fit_batch_size'],splits=splits)
                        inputs=input_bank(parent,tensors['fit'],mean,std,config['fit_batch_size']) if phase=='native' else None
                        for fraction,target in zip(config['Q_equivalent_removal'],config['target_real_parameters']):
                            worker.condition(ds,seed,fraction,target,parent,bank,inputs,tensors,labels,mean,std,phase=='native')
                        del parent,bank,inputs;gc.collect();torch.cuda.empty_cache()
                    del tensors,labels,mean,std;gc.collect();torch.cuda.empty_cache()
            worker.state(stage='final_audit');worker.finalize();worker.state(stage='completed')
            write(out/'state.json',{'status':'completed','updated_utc':now(),'test_access':False,'confirmatory_runs_authorized':False})
            print('Real-valued control complete; audit passed. Confirmatory protocol requires user approval.',flush=True)
        except BaseException as exc:
            worker.export();write(out/'state.json',{'status':'interrupted' if isinstance(exc,InterruptedError) else 'failed',
                'exception':repr(exc),'updated_utc':now(),'test_access':False});raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true')
    args=parser.parse_args();config=read(ROOT/CONFIG);torch.set_num_threads(config['cpu_threads'])
    if args.prepare:prepare(config)
    elif args.run:run(config)
    else:parser.error('Choose --prepare or --run')


if __name__=='__main__':main()
