"""Serial, resumable E1/E2/E3 execution under the unchanged user v2 GO rules."""
import argparse
from copy import deepcopy
import csv
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from scripts.go_no_go_e0 import (ROOT,CONFIG,read,write,now,source,parent_model,cache_data,
                                register,native_path,load_native)
from scripts.cifar_grouping_severity import local_sources
from scripts.run_activation_queue import lock
from scripts.paper_a_controls import cumulative_bn
from src.cnn_training import seed_everything,evaluate
from src.data.cifar_cached import file_sha256
from src.trainable_map_repair import atomic_save
from src.compression.structure_cost import make_model,describe
from src.go_no_go_data import test_guard
from src.go_no_go_compensation import parent_bank,plain,grail_model,direct_model,reconstruction
from src.go_no_go_selection import DegenerateTaylorImportance
from src.go_no_go_e1 import basic_masks,wanda_scores,greedy_direct_masks
from src.go_no_go_training import repair,epoch_lr
from src.go_no_go_decision import evaluate as decide
from src.go_no_go_reporting import analyze

PHASE_DOC='results/go_no_go/PROTOCOL_E1_E2_E3.md'
PHASE_CONFIG='configs/go_no_go_followup.json'


def pin(config):
    out=ROOT/config['output'];register(config)
    sources=local_sources(['scripts/go_no_go_followup.py','scripts/go_no_go_night_queue.py','src/go_no_go_e1.py',
            'src/go_no_go_training.py','tests_torch/test_go_no_go_followup.py'])
    definition={'source_hashes':{p:file_sha256(ROOT/p) for p in sources},
        'phase_config':read(ROOT/PHASE_CONFIG),'phase_config_sha256':file_sha256(ROOT/PHASE_CONFIG),
        'phase_protocol_sha256':file_sha256(ROOT/PHASE_DOC),
        'global_protocol_sha256':file_sha256(out/'protocol.json'),
        'additional_checks_sha256':file_sha256(out/'additional_checks.json'),
        'initial_compute_estimate_sha256':file_sha256(out/'compute_estimate.json'),
        'unchanged_GO_rules':config['thresholds']}
    path=out/'followup_protocol.json'
    if path.exists() and read(path)!=definition:raise ValueError('Follow-up frozen definition drift')
    if not path.exists():write(path,definition)
    return definition


def artifact_folder(out,row):return out/row.get('artifact_run_id',row['run_id'])


def check_row(out,row):
    folder=artifact_folder(out,row)
    for filename,key in [('model.pt','checkpoint_sha256'),('validation_logits.pt','logits_sha256')]:
        if file_sha256(folder/filename)!=row[key]:raise ValueError('Completed result artifact changed: '+str(folder))


def all_rows(out):
    return [read(p) for phase in ('E0','E1','E2','E3') for p in sorted((out/phase).glob('*/seed_*/f_*/*/budget_*/result.json'))]


def summarize(config,status):
    out=ROOT/config['output'];rows=all_rows(out);decision=decide(rows,config['thresholds'])
    counts={phase:sum(r['phase']==phase for r in rows) for phase in ('E0','E1','E2','E3')}
    write(out/'summary.json',{'status':status,'completed_by_phase':counts,'decisions':decision,
        'rows':rows,'new_test_access':False,'updated_utc':now()})
    columns=['phase','dataset','architecture','seed','fraction','selection','random_draw','method',
        'repair_recipe','budget','label_setting','validation_accuracy','validation_ce',
        'CHECK_reconstruction_error','projected_away_energy','real_parameters','wall_seconds','gpu_hours','run_id','artifact_run_id']
    for phase in counts:
        with (out/(phase+'_runs.csv')).open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
            for r in rows:
                if r['phase']==phase:writer.writerow({k:r.get(k) for k in columns})
    lines=['# Go/no-go pilot v2','',f'Status: {status}. Completed rows: {counts}.','',
        '## Mechanical decisions','', '```json',json.dumps(decision,indent=2),'```','',
        'Missing conditions are PENDING. The final scientific decision belongs to the user.','',
        '## Measurements','',
        'All model-quality endpoints use explored validation, fixed final epoch. FIT is label-free; CHECK only local error.',
        'No new test predictions. Reused rows share artifacts and are not independent replications.',
        'Native compensation is fitted once per mask; each nonzero budget is a separate complete cosine run.',
        'Scratch uses the source optimizer, LR endpoints, weight decay and augmentation with epoch-wise full-budget cosine;',
        'its stream seeds are matched to repair. The resumable loop uses AMP throughout (the historical parent had an FP32 audit first batch).',
        'Historical source-training cost is logged separately, and is never counted as free in total-cost comparisons.',
        'GPU-hours are allocated wall time, not utilization integration. Source/input hashes and reload checks are retained.','',
        '## Numerical checks and deviations','',
        'Official GRAIL standalone class runs on real CNN6 and matches merged weights below1e-6.',
        'Additional FIT-only checks show the residual-only legacy real C_feat is not identical at positive ridge:',
        'its kept columns are exactly identity, whereas official GRAIL also regularizes their reconstruction.',
        'All six parents pass the approved pseudo-label CE S5 nonzero/nonconstant check at all six sites.',
        'See readiness.json, additional_checks.json, followup_protocol.json and DEVIATIONS.md.',
        'GRAIL-dense has a different physical parameter budget. No method-novelty or acceptance claim.','']
    (out/'REPORT_go_no_go.md').write_text('\n'.join(lines),encoding='utf-8')
    return rows,decision


class Worker:
    def __init__(self,config):
        self.config=config;self.out=ROOT/config['output'];self.started=time.perf_counter()
        path=self.out/'followup_compute_usage.json'
        self.previous=read(path)['elapsed_seconds'] if path.exists() else 0.
        self.limit=2*read(self.out/'compute_estimate.json')['estimated_total_gpu_seconds']
    def guard(self):
        elapsed=self.previous+time.perf_counter()-self.started
        write(self.out/'followup_compute_usage.json',{'elapsed_seconds':elapsed,'updated_utc':now()})
        e0=read(self.out/'E0_compute_usage.json')['elapsed_seconds']
        if (self.out/'STOP').exists():raise InterruptedError('STOP requested')
        if elapsed+e0>self.limit:raise InterruptedError('Initial whole-pilot compute estimate exceeded2x; user review required')
    def state(self,**fields):
        self.guard();write(self.out/'state.json',{'status':'running','pid':os.getpid(),**fields,'updated_utc':now()})
    def alias(self,target,source_row,phase,**fields):
        check_row(self.out,source_row)
        row={**source_row,**fields,'phase':phase,'run_id':target.relative_to(self.out).as_posix(),
            'artifact_run_id':source_row.get('artifact_run_id',source_row['run_id']),
            'wall_seconds':0.,'gpu_hours':0.,'reused_wall_seconds':source_row['wall_seconds'],
            'reused_exact_condition':True}
        write(target/'result.json',row);return row
    def native(self,parent,bank,tensors,mean,std,ds,seed,fraction,selection,method,masks,source_config):
        if selection=='S1':
            path=native_path(self.out,ds,seed,fraction,method)
            if read(path/'native.json')['masks']!=masks:raise AssertionError('S1 mask replay mismatch')
            return path
        path=self.out/'native'/ds/f'seed_{seed}'/f'f_{round(1000*fraction):03d}'/(selection+'_'+method)
        if (path/'native.json').exists():
            if read(path/'native.json')['masks']!=masks:raise ValueError('Follow-up mask drift')
            return path
        start=time.perf_counter();diagnostic={};self.state(stage='native_compensation',dataset=ds,seed=seed,fraction=fraction,selection=selection,method=method)
        if method=='C_direct':model,diagnostic=direct_model(parent,masks,bank,tensors,mean,std,self.config['ridge_alpha'],self.config['fit_batch_size'])
        elif method=='GRAIL+proj':model,diagnostic=grail_model(parent,masks,bank,True,self.config['ridge_alpha'])
        else:
            model=plain(parent,masks)
            if method=='C_bn':diagnostic={'BN':cumulative_bn(model,tensors['fit'],mean,std,self.config['fit_batch_size'])}
            elif method!='C_none':raise ValueError(method)
        compact_config={**source_config,'quaternion_widths':[len(masks[i]) for i in (0,2,4)]}
        atomic_save({'model':{k:v.detach().cpu() for k,v in model.state_dict().items()}},path/'native.pt')
        write(path/'native.json',{'sha256':file_sha256(path/'native.pt'),'dataset':ds,'family':'quaternion',
            'compact_config':compact_config,'masks':masks,'diagnostics':diagnostic,'counts':describe(model),
            'native_wall_seconds':time.perf_counter()-start})
        del model;gc.collect();torch.cuda.empty_cache();return path
    def run_model(self,phase,target,native,parent,bank,tensors,labels,mean,std,ds,seed,fraction,
                  selection,method,budget,source_config,masks,recipe_name='FT-low',draw=None):
        self.guard()
        if (target/'result.json').exists():
            row=read(target/'result.json');check_row(self.out,row);return row
        start=time.perf_counter();self.state(phase=phase,stage='repair',dataset=ds,seed=seed,fraction=fraction,
            selection=selection,method=method,budget=budget,repair_recipe=recipe_name)
        if method=='scratch':
            compact_config={**source_config,'quaternion_widths':[len(masks[i]) for i in (0,2,4)]}
            seed_everything(seed);model=make_model(compact_config,ds,'bn','quaternion').to(self.config['device'])
            meta={'compact_config':compact_config,'family':'quaternion','native_wall_seconds':0.}
        else:model,meta=load_native(native,self.config['device'])
        history=[];counts={'attempted':0,'successful':0}
        recipe={**self.config['repair'],'epochs':budget}
        if method=='scratch' or recipe_name=='LR-rewind':
            total=source_config['epochs'] if recipe_name=='LR-rewind' else budget
            offset=source_config['epochs']-budget if recipe_name=='LR-rewind' else 0
            base,minimum=source_config['learning_rate'],source_config['minimum_learning_rate']
            recipe.update(learning_rate=epoch_lr(base,minimum,total,offset),minimum_learning_rate=minimum,
                weight_decay=source_config['weight_decay'],schedule='epoch_cosine',
                epoch_schedule={'base':base,'minimum':minimum,'total':total,'offset':offset})
        if budget:
            def progress(row,counts):
                self.state(phase=phase,stage='repair',dataset=ds,seed=seed,fraction=fraction,selection=selection,
                    method=method,budget=budget,repair_recipe=recipe_name,epoch=row['epoch'])
                print(f'{phase} {ds} seed{seed} f{fraction} {selection} {method} {recipe_name}: {row["epoch"]}/{budget}',flush=True)
            model,history,counts,done=repair(model,tensors,labels,mean,std,recipe,seed,target/'last.pt',self.out/'STOP',progress,lambda n:self.guard() if n%100==0 else None)
            if not done:raise InterruptedError('Training interrupted; completed epochs retained')
        score,logits=evaluate(model,tensors['validation'],labels['validation'],mean,std,self.config['repair']['batch_size'])
        local=reconstruction(model,parent,masks,bank,tensors,mean,std,self.config['fit_batch_size'])
        atomic_save({'model':{k:v.detach().cpu() for k,v in model.state_dict().items()}},target/'model.pt')
        atomic_save({'logits':torch.from_numpy(logits),'labels':labels['validation'].cpu()},target/'validation_logits.pt')
        replica=make_model(meta['compact_config'],ds,'bn',meta['family']).to(self.config['device'])
        replica.load_state_dict(torch.load(target/'model.pt',map_location=self.config['device'],weights_only=True)['model'])
        replay,z=evaluate(replica,tensors['validation'],labels['validation'],mean,std,self.config['repair']['batch_size'])
        if replay!=score or not np.array_equal(z,logits):raise AssertionError('Follow-up checkpoint reload mismatch')
        elapsed=time.perf_counter()-start
        row={'phase':phase,'dataset':ds,'architecture':'CNN6','seed':seed,'fraction':fraction,
            'selection':selection,'random_draw':draw,'method':method,'budget':budget,'repair_recipe':recipe_name,
            'label_setting':'CE','validation_accuracy':score['accuracy'],'validation_ce':score['cross_entropy'],
            'validation_correct':int((np.argmax(logits,1)==labels['validation'].cpu().numpy()).sum()),'validation_n':len(logits),
            'CHECK_reconstruction_error':local['pooled_mse'],'CHECK_per_site':local['per_site'],
            'projected_away_energy':None,'real_parameters':sum(p.numel() for p in model.parameters()),
            'wall_seconds':elapsed,'gpu_hours':elapsed/3600,'native_wall_seconds':meta['native_wall_seconds'],
            'history':history,'optimizer_counts':counts,'recipe':recipe,'final_epoch_primary':True,
            'run_id':target.relative_to(self.out).as_posix(),'checkpoint_sha256':file_sha256(target/'model.pt'),
            'logits_sha256':file_sha256(target/'validation_logits.pt'),'reload_exact':True,'test_inference':False}
        write(target/'result.json',row);summarize(self.config,'running')
        print(f'DONE {phase} {ds} seed{seed} f{fraction} {selection} {method} {recipe_name} budget{budget}: {100*score["accuracy"]:.2f}%',flush=True)
        del model,replica;gc.collect();torch.cuda.empty_cache();return row


def target_path(out,phase,ds,seed,fraction,condition,budget):
    return out/phase/ds/f'seed_{seed}'/f'f_{round(1000*fraction):03d}'/condition/f'budget_{budget:03d}'


def e1(worker):
    config=worker.config;out=worker.out
    checked=read(out/'additional_checks.json')
    if checked['status']!='passed':raise RuntimeError('S5 numerical prerequisites failed')
    for ds in config['datasets']:
        tensors,labels,mean,std=cache_data(ds,config['device'])
        for seed in config['seeds']:
            seed_everything(seed);parent=parent_model(ds,seed,config['device']);_,source_config=source(ds,seed)
            worker.state(phase='E1',stage='FIT_CHECK_parent_collection',dataset=ds,seed=seed)
            bank=parent_bank(parent,tensors,mean,std,config['fit_batch_size'])
            taylor=next(r for r in checked['S5'] if r['dataset']==ds and r['seed']==seed)
            wanda=wanda_scores(parent,tensors['fit'],mean,std,config['fit_batch_size'])
            cases=[('S0',draw) for draw in range(3)]+[(s,None) for s in ('S1','S2','S3','S4','S5','S7','S6')]
            for fraction in config['fractions']:
                for selection,draw in cases:
                    worker.guard();name=selection+(f'_draw{draw}' if draw is not None else '')
                    mask_path=out/'E1_masks'/ds/f'seed_{seed}'/f'f_{round(1000*fraction):03d}'/(name+'.json')
                    if mask_path.exists():masks=read(mask_path)['masks']
                    else:
                        start=time.perf_counter();audit={}
                        worker.state(phase='E1',stage='selection',dataset=ds,seed=seed,fraction=fraction,selection=selection,random_draw=draw)
                        if selection=='S6':
                            def progress(**fields):
                                worker.state(phase='E1',stage='S6_fresh_candidate_refits',dataset=ds,seed=seed,fraction=fraction,**fields)
                                print(f'E1 S6 {ds} seed{seed} f{fraction}: {fields}',flush=True)
                            masks,audit=greedy_direct_masks(parent,bank,tensors['fit'],mean,std,fraction,
                                config['ridge_alpha'],config['fit_batch_size'],progress)
                        else:masks=basic_masks(parent,bank,fraction,selection,seed,draw or 0,taylor,wanda)
                        write(mask_path,{'masks':masks,'selection':selection,'random_draw':draw,'seed':seed,
                            'dataset':ds,'fraction':fraction,'audit':audit,'wall_seconds':time.perf_counter()-start,
                            'protocol_sha256':file_sha256(out/'followup_protocol.json'),'true_labels_used':False})
                    native=worker.native(parent,bank,tensors,mean,std,ds,seed,fraction,name,'C_direct',masks,source_config)
                    for budget in (0,1):
                        target=target_path(out,'E1',ds,seed,fraction,name+'_C_direct',budget)
                        if selection=='S1':
                            original=read(native/f'budget_{budget:03d}'/'result.json')
                            worker.alias(target,original,'E1',selection='S1',random_draw=None)
                        else:worker.run_model('E1',target,native,parent,bank,tensors,labels,mean,std,ds,seed,
                            fraction,selection,'C_direct',budget,source_config,masks,draw=draw)
            del parent,bank;gc.collect();torch.cuda.empty_cache()
        del tensors,labels,mean,std;gc.collect();torch.cuda.empty_cache()


def chosen_selection(config):
    _,decision=summarize(config,'selecting_E2_E3_mask')
    if decision['E1']['verdict']=='PENDING':raise RuntimeError('E1 is incomplete; do not silently choose the E2 mask')
    return 'S6' if decision['E1']['verdict']=='GO' else 'S1'


def e2_or_e3(worker,phase):
    config=worker.config;out=worker.out;selection=chosen_selection(config)
    if phase=='E2':budgets=(3,1,10,30,50)
    else:budgets=(10,30)
    for budget in budgets:
        for ds in config['datasets']:
            tensors,labels,mean,std=cache_data(ds,config['device'])
            for seed in config['seeds']:
                seed_everything(seed);parent=parent_model(ds,seed,config['device']);source_folder,source_config=source(ds,seed)
                worker.state(phase=phase,stage='FIT_CHECK_parent_collection',dataset=ds,seed=seed,budget=budget)
                bank=parent_bank(parent,tensors,mean,std,config['fit_batch_size'])
                history_path=source_folder/'quaternion/training.csv'
                with history_path.open(encoding='utf-8') as handle:source_epochs=list(csv.DictReader(handle))
                write(out/'source_training_cost'/ds/f'seed_{seed}.json',{'source_folder':source_folder.relative_to(ROOT).as_posix(),
                    'epochs':len(source_epochs),'epoch_wall_seconds':sum(float(r['epoch_seconds']) for r in source_epochs),
                    'note':'Historical full-width parent training, separate from post-compression costs; inherited parent uses historical validation selection.'})
                for fraction in ((.75,) if phase=='E3' else config['fractions']):
                    mask_record=read(out/'E1_masks'/ds/f'seed_{seed}'/f'f_{round(1000*fraction):03d}'/(selection+'.json'))
                    masks=mask_record['masks']
                    methods=('C_direct','GRAIL+proj','C_none') if phase=='E3' else (('scratch',) if budget==50 else ('C_direct','GRAIL+proj','C_none','C_bn','scratch'))
                    for method in methods:
                        native=None if method=='scratch' else worker.native(parent,bank,tensors,mean,std,ds,seed,fraction,selection,method,masks,source_config)
                        recipes=('FT-low','LR-rewind') if phase=='E3' else ('FT-low',)
                        for recipe in recipes:
                            condition=selection+'_'+method+'_'+recipe
                            target=target_path(out,phase,ds,seed,fraction,condition,budget)
                            if phase=='E3' and recipe=='FT-low':
                                original=read(target_path(out,'E2',ds,seed,fraction,condition,budget)/'result.json')
                                worker.alias(target,original,'E3');continue
                            if phase=='E2' and selection=='S1' and budget in (1,3) and method!='scratch':
                                original=read(native/f'budget_{budget:03d}'/'result.json')
                                worker.alias(target,original,'E2');continue
                            worker.run_model(phase,target,native,parent,bank,tensors,labels,mean,std,ds,seed,fraction,
                                selection,method,budget,source_config,masks,recipe_name=recipe)
                del parent,bank;gc.collect();torch.cuda.empty_cache()
            del tensors,labels,mean,std;gc.collect();torch.cuda.empty_cache()


def run(phase):
    config=read(ROOT/CONFIG);torch.set_num_threads(config['cpu_threads']);out=ROOT/config['output']
    if not (out/'completion_audit_E0.json').exists():raise RuntimeError('Complete and audit E0 before follow-up')
    with lock('compression_curve_runner.lock'),test_guard():
        definition=pin(config);worker=Worker(config)
        try:
            if phase=='E1':e1(worker)
            else:e2_or_e3(worker,phase)
            rows,decision=summarize(config,phase+'_completed')
            checked=[r for r in rows if r['phase']==phase]
            expected={'E1':360,'E2':378,'E3':72}[phase]
            if len(checked)!=expected:raise AssertionError(f'{phase} completion rows {len(checked)} != {expected}')
            for row in checked:check_row(out,row)
            if pin(config)!=definition:raise AssertionError('End-of-phase registration drift')
            write(out/('completion_audit_'+phase+'.json'),{'status':'passed','rows':len(checked),
                'artifact_hashes':2*len(checked),'source_hashes':len(definition['source_hashes']),'updated_utc':now()})
            write(out/'state.json',{'status':phase+'_completed','updated_utc':now(),'decisions':decision})
            analyze(rows,out,'S6' if decision['E1']['verdict']=='GO' else 'S1')
        except BaseException as exc:
            status='paused' if isinstance(exc,InterruptedError) else 'failed'
            write(out/'state.json',{'status':status,'phase':phase,'exception':repr(exc),'updated_utc':now()})
            with (out/'failures.jsonl').open('a',encoding='utf-8') as handle:handle.write(json.dumps({'phase':phase,'exception':repr(exc),'utc':now()})+'\n')
            summarize(config,status);raise
        finally:worker.guard()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=('E1','E2','E3'),required=True)
    run(parser.parse_args().phase)
