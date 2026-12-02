"""Frozen A1--A6 diagnostic queue; full operational 2x2x2 attribution table."""
import argparse
from copy import deepcopy
import csv
import gc
import itertools
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from scripts.compensation_diagnostics import (ROOT,OLD,read,write,now,table,checked_old,
    native_path,load_native,assert_state_equal,archived_logits,awake,pin as pin_diagnostics)
from scripts.go_no_go_e0 import cache_data,parent_model
from scripts.cifar_grouping_severity import local_sources
from scripts.run_activation_queue import lock
from src.attribution_ablation import (input_bank,factorial_fit,without_readout_compensation,
    all_first_epoch_losses)
from src.cnn_training import evaluate,seed_everything,first_update_audit
from src.compression.structure_cost import describe,release_consumers
from src.go_no_go_compensation import parent_bank,bn_masks,reconstruction,plain
from src.go_no_go_data import test_guard
from src.go_no_go_resilient_io import sharing_retry
from src.go_no_go_training import repair
from src.trainable_map_repair import atomic_save
from src.data.cifar_cached import file_sha256

CONFIG='configs/attribution_ablation.json'
PRIOR=ROOT/'results/compensation_diagnostics'
METHODS=['C_direct','C_none','GRAIL+proj']


def cell_name(objective,structure,sequential):
    return '_'.join([objective,structure,'sequential' if sequential else 'parent_inputs'])


def pin(config,freeze=False):
    previous=pin_diagnostics(read(ROOT/'configs/compensation_diagnostics.json'))
    names=local_sources([CONFIG,'scripts/attribution_ablation.py','src/attribution_ablation.py',
        'tests_torch/test_attribution_ablation.py'])
    sources={**previous['source_hashes'],**{p:file_sha256(ROOT/p) for p in names}}
    doc='results/attribution_ablation/PROTOCOL.md';sources[doc]=file_sha256(ROOT/doc)
    inputs=dict(previous['input_hashes'])
    for path in [PRIOR/'completion_audit.json',PRIOR/'D3_validation_modes.csv',PRIOR/'D3_first_epoch_losses.csv',
                 *sorted((PRIOR/'runs'/'D3').glob('*/*/*/*/*/result.json'))]:
        inputs[path.relative_to(ROOT).as_posix()]=file_sha256(path)
    definition={'config':config,'source_hashes':sources,'input_hashes':inputs,
        'previous_protocol_sha256':file_sha256(PRIOR/'protocol.json'),'environment':previous['environment'],
        'test_access':False,'validation_selection':False}
    path=ROOT/config['output']/'protocol.json'
    if path.exists() and read(path)!=definition:
        raise ValueError('Frozen attribution definition changed; add a new module')
    if freeze and not path.exists():write(path,definition)
    return definition


def mean_rows(rows,keys,metrics):
    result=[]
    groups=sorted({tuple(r[k] for k in keys) for r in rows})
    for group in groups:
        part=[r for r in rows if tuple(r[k] for k in keys)==group]
        if len(part)!=3:continue
        result.append({**dict(zip(keys,group)),'seed':'mean','seeds':3,
            **{k:float(np.mean([r[k] for r in part])) for k in metrics}})
    return result


def existing_bn_summary(out):
    with (PRIOR/'D3_validation_modes.csv').open(encoding='utf-8',newline='') as handle:
        records=list(csv.DictReader(handle))
    rows=[]
    for original in records:
        if original['bn_train']!='False' or original['training_augmentation']!='False':continue
        key=['dataset','seed','fraction','method']
        part=[r for r in records if all(r[k]==original[k] for k in key)]
        row={k:original[k] for k in key};row['seed']=int(row['seed']);row['fraction']=float(row['fraction'])
        row.update(accuracy=float(original['accuracy']),ce=float(original['ce']))
        for bn,aug,name in [('True','False','batch_bn'),('False','True','augmentation'),('True','True','combined')]:
            r=next(r for r in part if r['bn_train']==bn and r['training_augmentation']==aug)
            row[name+'_accuracy']=float(r['accuracy']);row[name+'_ce']=float(r['ce'])
            row[name+'_accuracy_change_pp']=100*(float(r['accuracy'])-row['accuracy'])
        rows.append(row)
    metrics=[k for k in rows[0] if k not in ('dataset','seed','fraction','method')]
    table(out/'A5_BN_augmentation.csv',rows+mean_rows(rows,['dataset','fraction','method'],metrics))


class Worker:
    def __init__(self,config):
        self.config=config;self.out=ROOT/config['output'];self.started=time.perf_counter()
        path=self.out/'compute_usage.json'
        self.previous=read(path)['allocated_seconds'] if path.exists() else 0.

    def guard(self):
        if (self.out/'STOP').exists():raise InterruptedError('Attribution STOP requested')

    def state(self,**fields):
        self.guard()
        write(self.out/'compute_usage.json',{'allocated_seconds':self.previous+time.perf_counter()-self.started,
            'updated_utc':now(),'note':'Allocated session wall time, not integrated GPU utilization'})
        write(self.out/'state.json',{'status':'running','pid':os.getpid(),'updated_utc':now(),**fields})

    def score(self,model,bank,parent,masks,tensors,labels,mean,std,path,fields):
        score,logits=evaluate(model,tensors['validation'],labels['validation'],mean,std,self.config['validation_batch_size'])
        errors=reconstruction(model,parent,masks,bank,tensors,mean,std,self.config['fit_batch_size'])
        atomic_save({'model':{k:v.cpu() for k,v in model.state_dict().items()}},path/'model.pt')
        atomic_save({'logits':torch.from_numpy(logits),'labels':labels['validation'].cpu()},path/'validation_logits.pt')
        # Serialization must preserve the deployed function.
        replay=deepcopy(model)
        replay.load_state_dict(torch.load(path/'model.pt',map_location=self.config['device'],weights_only=True)['model'])
        _,z=evaluate(replay,tensors['validation'],labels['validation'],mean,std,self.config['validation_batch_size'])
        if not np.array_equal(z,logits):raise AssertionError('Attribution reload logits changed')
        row={**fields,'accuracy':score['accuracy'],'ce':score['cross_entropy'],
            'CHECK_mse':errors['pooled_mse'],'CHECK_per_site':errors['per_site'],
            **describe(model),'checkpoint_sha256':file_sha256(path/'model.pt'),
            'logits_sha256':file_sha256(path/'validation_logits.pt'),'reload_exact':True,'test_access':False}
        write(path/'result.json',row)
        return row,torch.from_numpy(logits)

    def factorial(self,ds,seed,fraction,parent,bank,inputs,tensors,labels,mean,std):
        masks=bn_masks(parent,fraction)
        for objective,structure,sequential in itertools.product(['activation','output'],['dense','hamilton'],[False,True]):
            name=cell_name(objective,structure,sequential)
            path=self.out/'runs'/'factorial'/ds/str(seed)/str(fraction)/name
            if (path/'result.json').exists():continue
            self.state(stage='factorial',dataset=ds,seed=seed,fraction=fraction,cell=name)
            model,audit=factorial_fit(parent,masks,bank,inputs,tensors,mean,std,objective,structure,sequential,
                self.config['alpha'],self.config['fit_batch_size'])
            reference=None
            if objective=='activation' and not sequential:reference='GRAIL-dense' if structure=='dense' else 'GRAIL+proj'
            elif objective=='output' and structure=='hamilton' and sequential:reference='C_direct'
            if reference:
                expected,_=load_native(native_path(OLD,ds,seed,fraction,reference),self.config['device'])
                assert_state_equal(model,expected,'factorial reference '+reference)
            fields={'dataset':ds,'seed':seed,'fraction':fraction,'objective':objective,'structure':structure,
                'sequential':sequential,'cell':name,'budget':0,'fits':audit,
                'reference_method':reference,'alpha':self.config['alpha']}
            row,logits=self.score(model,bank,parent,masks,tensors,labels,mean,std,path,fields)
            if reference:
                original,_=checked_old(ds,seed,fraction,reference,0)
                if not torch.equal(logits,archived_logits(ds,seed,fraction,reference)):
                    raise AssertionError('Factorial reference logits changed')
                if abs(row['CHECK_mse']-original['CHECK_reconstruction_error'])>1e-10:
                    raise AssertionError('Factorial reference CHECK reconstruction changed')
            print(f'A1--A3 {ds} seed{seed} f{fraction} {name}: acc={row["accuracy"]:.4f}',flush=True)
            self.export();del model

    def parent(self,ds,seed,parent,tensors,labels,mean,std):
        path=self.out/'runs'/'A4'/ds/str(seed)/'result.json'
        if path.exists():return
        self.state(stage='A4_parent',dataset=ds,seed=seed)
        score,_=evaluate(parent,tensors['validation'],labels['validation'],mean,std,self.config['validation_batch_size'])
        write(path,{'dataset':ds,'seed':seed,'accuracy':score['accuracy'],'ce':score['cross_entropy'],
            'CHECK_mse':0.,'CHECK_error_definition':'parent versus identical parent',**describe(parent),'test_access':False})

    def loss_replay(self,ds,seed,fraction,method,horizon,tensors,labels,mean,std):
        path=self.out/'runs'/'A5'/ds/str(seed)/str(fraction)/method/str(horizon)
        if (path/'result.json').exists():return
        self.state(stage='A5_full_loss_replay',dataset=ds,seed=seed,fraction=fraction,method=method,horizon=horizon)
        model,_=load_native(native_path(OLD,ds,seed,fraction,method),self.config['device'])
        recipe={**read(ROOT/'configs/go_no_go_e0.json')['repair'],'epochs':horizon}
        batches=(len(tensors['train'])+recipe['batch_size']-1)//recipe['batch_size']
        first_stop=path/'FIRST_EPOCH_STOP';last=path/'last.pt'
        # Replays are measurements from native state; interrupted first epochs repeat.
        for p in (first_stop,last):
            if p.exists():p.unlink()
        def finish(row,counts):
            self.state(stage='A5_full_loss_replay',dataset=ds,seed=seed,fraction=fraction,method=method,horizon=horizon,epoch=1)
            first_stop.write_text('First epoch complete, original horizon retained.\n',encoding='utf-8')
        with all_first_epoch_losses(model,batches) as losses:
            _,history,counts,_=repair(model,tensors,labels,mean,std,recipe,seed,last,first_stop,finish,
                lambda n:self.guard() if n%100==0 else None)
        original=read(PRIOR/'runs'/'D3'/ds/str(seed)/str(fraction)/method/str(horizon)/'result.json')
        for k in ['train_augmented_loss','train_augmented_accuracy','learning_rate_end','validation']:
            if history[0][k]!=original['history'][0][k]:raise AssertionError('A5 first epoch differs from D3 replay')
        if len(losses)!=batches or any(losses[int(r['iteration'])-1]!=r['loss'] for r in original['rows']):
            raise AssertionError('A5 sampled loss replay differs from D3')
        if not all(np.isfinite(v) for v in losses) or losses[0]<=0:raise AssertionError('Undefined/nonfinite initial loss ratio')
        row={'dataset':ds,'seed':seed,'fraction':fraction,'method':method,'horizon':horizon,
            'initial_loss':losses[0],'max_loss':max(losses),'spike_ratio':max(losses)/losses[0],
            'max_iteration':int(np.argmax(losses))+1,'iterations':batches,'exact_D3_replay':True,
            'losses':losses,'history':history,'optimizer_counts':counts}
        write(path/'result.json',row)
        print(f'A5 {ds} seed{seed} f{fraction} {method} horizon{horizon}: spike={row["spike_ratio"]:.3f}',flush=True)

    def head_ablation(self,ds,seed,fraction,parent,bank,tensors,labels,mean,std):
        masks=bn_masks(parent,fraction)
        for budget in self.config['A6_budgets']:
            path=self.out/'runs'/'A6'/ds/str(seed)/str(fraction)/str(budget)
            if (path/'result.json').exists():continue
            self.state(stage='A6_readout_ablation',dataset=ds,seed=seed,fraction=fraction,budget=budget)
            direct,_=load_native(native_path(OLD,ds,seed,fraction,'C_direct'),self.config['device'])
            removed,_=load_native(native_path(OLD,ds,seed,fraction,'C_none'),self.config['device'])
            model=without_readout_compensation(direct,removed)
            history=[];counts={'attempted':0,'successful':0}
            if budget:
                recipe={**read(ROOT/'configs/go_no_go_e0.json')['repair'],'epochs':budget}
                def progress(row,counts):
                    self.state(stage='A6_readout_ablation',dataset=ds,seed=seed,fraction=fraction,budget=budget,epoch=row['epoch'])
                    print(f'A6 {ds} seed{seed} f{fraction}: {row["epoch"]}/{budget}',flush=True)
                model,history,counts,done=repair(model,tensors,labels,mean,std,recipe,seed,
                    path/'last.pt',self.out/'STOP',progress)
                if not done:raise InterruptedError('A6 paused; completed epoch retained')
            self.score(model,bank,parent,masks,tensors,labels,mean,std,path,
                {'dataset':ds,'seed':seed,'fraction':fraction,'budget':budget,'method':'direct_sites_0_4_plain_site_5',
                 'alpha':.001,'native_readout_only_change_verified':True,'history':history,'optimizer_counts':counts})
            self.export()

    def export(self):
        factorial=[read(p) for p in sorted((self.out/'runs'/'factorial').glob('*/*/*/*/result.json'))]
        scalar=lambda row:{k:v for k,v in row.items() if not isinstance(v,(dict,list))}
        columns=['accuracy','ce','CHECK_mse','real_parameters']
        means=mean_rows(factorial,['dataset','fraction','objective','structure','sequential'],columns)
        table(self.out/'A1_A3_factorial.csv',[scalar(r) for r in factorial]+means)
        per_site=[{**{k:r[k] for k in ['dataset','seed','fraction','objective','structure','sequential']},
            'site_index':i,**site} for r in factorial for i,site in enumerate(r['CHECK_per_site'])]
        table(self.out/'A1_A3_CHECK_sites.csv',per_site)
        parents=[read(p) for p in sorted((self.out/'runs'/'A4').glob('*/*/result.json'))]
        table(self.out/'A4_parents.csv',[scalar(r) for r in parents]+mean_rows(parents,['dataset'],columns))
        loss=[read(p) for p in sorted((self.out/'runs'/'A5').glob('*/*/*/*/*/result.json'))]
        table(self.out/'A5_loss_spikes.csv',[scalar(r) for r in loss]+mean_rows(loss,
            ['dataset','fraction','method','horizon'],['initial_loss','max_loss','spike_ratio']))
        ablation=[read(p) for p in sorted((self.out/'runs'/'A6').glob('*/*/*/*/result.json'))]
        references=[]
        for ds,seed,fraction,budget in sorted({(r['dataset'],r['seed'],r['fraction'],r['budget']) for r in ablation}):
            for method in METHODS:
                r,folder=checked_old(ds,seed,fraction,method,budget)
                references.append({'dataset':ds,'seed':seed,'fraction':fraction,'budget':budget,'method':method,
                    'accuracy':r['validation_accuracy'],'ce':r['validation_ce'],
                    'CHECK_mse':r['CHECK_reconstruction_error'],'real_parameters':r['real_parameters'],
                    'reference_artifact':folder.relative_to(ROOT).as_posix()})
        all_heads=ablation+references
        table(self.out/'A6_readout_ablation.csv',[scalar(r) for r in all_heads]+mean_rows(all_heads,
            ['dataset','fraction','budget','method'],columns))
        progress={'factorial_cells':len(factorial),'factorial_expected':144,'parents':len(parents),'parents_expected':6,
            'A5_replays':len(loss),'A5_expected':72,'A6_endpoints':len(ablation),'A6_expected':24,
            'updated_utc':now(),'test_access':False,'method_rule_selected':False}
        write(self.out/'progress.json',progress)
        self.report(means,progress)

    def report(self,means,progress):
        lines=['# Attribution ablation A1--A6','',
            '## Hypotheses and fixed definitions','',
            '[Protocol](PROTOCOL.md). Diagnostic only, explored validation, no GO gates and no test access.',
            'No site/lambda rule is selected. Dense references have more real trainable parameters.',
            'Factorial axes: objective x structure-handling x parent-input/sequential fitting.',
            'Output cells share a GRAIL+projection penalty center; activation cells retain official zero-centered map ridge.',
            'The operational objective axis therefore includes a different regularization space/center; it is not a pure unregularized-loss causal effect.','',
            '## Measurements','',json.dumps(progress,sort_keys=True),'',
            'All accuracies below are percentages; means require all three parent seeds. CHECK error is pooled pre-BN consumer-output MSE.','',
            '### A1--A3: 2x2x2 table','',
            '| Dataset | Removed/site | Fit inputs | Activation: dense | Activation: +proj | Output: dense | Output: Hamilton |',
            '|---|---:|---|---|---|---|---|']
        for ds in self.config['datasets']:
            for fraction in self.config['fractions']:
                for sequential in (False,True):
                    values=[]
                    for objective,structure in [('activation','dense'),('activation','hamilton'),('output','dense'),('output','hamilton')]:
                        r=next((r for r in means if (r['dataset'],r['fraction'],r['objective'],r['structure'],r['sequential'])==
                            (ds,fraction,objective,structure,sequential)),None)
                        values.append('pending' if r is None else f'{100*r["accuracy"]:.2f}%; CE {r["ce"]:.4f}; CHECK {r["CHECK_mse"]:.4g}; P {r["real_parameters"]:.0f}')
                    lines.append(f'| {ds} | {100*fraction:.0f}% | {"sequential" if sequential else "parent retained"} | '+ ' | '.join(values)+' |')
        lines+=['','[All seed/mean cells](A1_A3_factorial.csv), [per-site CHECK errors](A1_A3_CHECK_sites.csv).',
            '[A4: uncompressed parents](A4_parents.csv).',
            '[A5b: absolute accuracies/CE and augmentation/BN changes in pp](A5_BN_augmentation.csv).',
            '[A5c: exact first-epoch initial/max loss and spike ratios](A5_loss_spikes.csv).',
            'A5c denominator is iteration1, numerator is maximum over EVERY first-epoch iteration; means average per-seed ratios.',
            '[A6: readout compensation removed, with fixed original references](A6_readout_ablation.csv).','',
            '## Interpretation and limitations','',
            'Report negative cells and interactions; the table is a comparison of specified regularized procedures.',
            'Fixed-parent-input local errors and deployed compressed-prefix CHECK errors need not agree.',
            'No validation-selected architecture, lambda, site policy, novelty or causal mechanism is claimed.',
            'Any future method rule must use FIT/CHECK only and be proposed to the user before use.',
            'Earlier studies used both official test datasets; this extension adds no test inference.','']
        (self.out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

    def finalize(self):
        self.export()
        progress=read(self.out/'progress.json')
        for actual,expected in [('factorial_cells',144),('parents',6),('A5_replays',72),('A6_endpoints',24)]:
            if progress[actual]!=expected:raise AssertionError('Incomplete attribution outputs: '+actual)
        definition=pin(self.config)
        checks=0
        for p in [*sorted((self.out/'runs'/'factorial').glob('*/*/*/*/result.json')),
                  *sorted((self.out/'runs'/'A6').glob('*/*/*/*/result.json'))]:
            r=read(p)
            for filename,key in [('model.pt','checkpoint_sha256'),('validation_logits.pt','logits_sha256')]:
                if file_sha256(p.parent/filename)!=r[key]:raise AssertionError('Attribution artifact drift')
                checks+=1
        paths=sorted((self.out/'runs').rglob('*.json'))
        manifest={p.relative_to(self.out).as_posix():file_sha256(p) for p in paths}
        temporary=self.out/'records.zip.tmp'
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
            for p in paths:bundle.write(p,p.relative_to(self.out).as_posix())
            bundle.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
        with zipfile.ZipFile(temporary) as bundle:
            if bundle.testzip() is not None:raise AssertionError('Attribution archive CRC failed')
            import hashlib
            for name,digest in manifest.items():
                if hashlib.sha256(bundle.read(name)).hexdigest()!=digest:raise AssertionError('Attribution archive hash failed')
        temporary.replace(self.out/'records.zip')
        write(self.out/'completion_audit.json',{'status':'passed',**progress,'artifact_checks':checks,
            'source_checks':len(definition['source_hashes']),'input_checks':len(definition['input_hashes']),
            'tables':{p.name:file_sha256(p) for p in sorted(self.out.glob('*.csv'))},
            'metadata_records':len(paths),'metadata_archive_sha256':file_sha256(self.out/'records.zip'),
            'completed_utc':now()})


def prepare(config):
    with lock('compression_curve_runner.lock'),test_guard():
        seed_everything(2026);checks=[]
        for ds in config['datasets']:
            parent=parent_model(ds,2026,config['device'])
            probe=plain(parent,bn_masks(parent,.5))
            size=32 if ds=='cifar' else 64
            x=torch.randn(16,3 if ds=='cifar' else 4,size,size,device=config['device'])
            y=torch.arange(16,device=x.device)%10
            for name,model in [('hamilton',deepcopy(probe)),('dense',release_consumers(probe))]:
                audit=first_update_audit(model,x,y,torch.optim.SGD(model.parameters(),lr=.001))
                checks.append({'dataset':ds,'structure':name,**audit})
        definition=pin(config,True)
        write(ROOT/config['output']/'readiness.json',{'status':'passed','checks':checks,
            'source_count':len(definition['source_hashes']),'created_utc':now()})


def run(config):
    out=ROOT/config['output']
    with lock('compression_curve_runner.lock'),test_guard(),awake(),sharing_retry(out):
        pin(config)
        if not (out/'protocol.json').exists() or read(out/'readiness.json')['status']!='passed':
            raise RuntimeError('Prepare attribution checks first')
        worker=Worker(config)
        try:
            existing_bn_summary(out)
            for ds in config['datasets']:
                tensors,labels,mean,std=cache_data(ds,config['device'])
                for seed in config['seeds']:
                    worker.state(stage='load_parent',dataset=ds,seed=seed)
                    seed_everything(seed)
                    parent=parent_model(ds,seed,config['device'])
                    worker.parent(ds,seed,parent,tensors,labels,mean,std)
                    bank=parent_bank(parent,tensors,mean,std,config['fit_batch_size'])
                    inputs=input_bank(parent,tensors['fit'],mean,std,config['fit_batch_size'])
                    for fraction in config['fractions']:
                        worker.factorial(ds,seed,fraction,parent,bank,inputs,tensors,labels,mean,std)
                    del inputs
                    for fraction in config['A5_fractions']:
                        for method in METHODS:
                            for horizon in config['A5_horizons']:
                                worker.loss_replay(ds,seed,fraction,method,horizon,tensors,labels,mean,std)
                    for fraction in config['A6_fractions']:
                        worker.head_ablation(ds,seed,fraction,parent,bank,tensors,labels,mean,std)
                    worker.export()
                    del parent,bank
                    gc.collect();torch.cuda.empty_cache()
                del tensors,labels,mean,std
                gc.collect();torch.cuda.empty_cache()
            worker.state(stage='final_audit')
            worker.finalize()
            worker.state(stage='completed')
            write(out/'state.json',{'status':'completed','updated_utc':now(),'test_access':False})
            print('A1--A6 complete; final audit passed.',flush=True)
        except BaseException as exc:
            worker.export()
            write(out/'state.json',{'status':'interrupted' if isinstance(exc,InterruptedError) else 'failed',
                'exception':repr(exc),'updated_utc':now(),'test_access':False})
            raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args();config=read(ROOT/CONFIG)
    torch.set_num_threads(config['cpu_threads'])
    if args.prepare:prepare(config)
    elif args.run:run(config)
    else:parser.error('Choose --prepare or --run')


if __name__=='__main__':main()
