"""Register, verify and execute E0 from the user v2 go/no-go brief."""
import argparse
from copy import deepcopy
import csv
import gc
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from scripts.cifar_grouping_severity import local_sources
from scripts.resnet_component_reassembly_pilot import read, write, now
from scripts.paper_a_controls import cumulative_bn
from scripts.run_activation_queue import lock
from src.cnn_training import seed_everything, evaluate, first_update_audit, prepare_batch
from src.finetuning import finetune
from src.data.cifar_cached import file_sha256
from src.trainable_map_repair import atomic_save
from src.compression.structure_cost import make_model, describe
from src.compression import multilayer as old
from src.go_no_go_data import test_guard, load_allowed
from src.go_no_go_compensation import (parent_bank,bn_masks,plain,feature_model,grail_model,
                                       direct_model,reconstruction,verify_official)
from src.go_no_go_decision import evaluate as decide

ROOT=Path(__file__).resolve().parents[1]
CONFIG='configs/go_no_go_e0.json'
NEW=[CONFIG,'scripts/go_no_go_e0.py','src/go_no_go_data.py','src/go_no_go_compensation.py',
     'src/go_no_go_decision.py','tests_torch/test_go_no_go.py']
GRAIL_FILES=['compensation/prune_compensation.py','compensation/folding_compensation.py',
             'compression/wanda_prune.py','LICENSE','README.md']


def source(dataset,seed):
    folder=ROOT/(('results/cifar_cnn' if seed==2026 else f'results/cnn_multiseed/seed_{seed}')
                 if dataset=='cifar' else f'results/eurosat_cnn/seed_{seed}')
    config=read(folder/'summary.json')['config']
    return folder,config


def parent_model(dataset,seed,device,kind='quaternion'):
    folder,config=source(dataset,seed)
    if kind=='real':
        from src.models.cifar_cnn_torch import CifarCNN
        model=CifarCNN('real',config['quaternion_widths'],config['real_widths'],config['dropout']).to(device)
    else:model=make_model(config,dataset,'bn','quaternion').to(device)
    model.load_state_dict(torch.load(folder/kind/'model.pt',map_location=device,weights_only=True)['model'])
    return model.eval()


def cache_data(dataset,device='cpu'):
    folder=ROOT/'.cache/go_no_go/data';path=folder/(dataset+'.pt');meta=folder/(dataset+'.json')
    if meta.exists():
        if file_sha256(path)!=read(meta)['sha256']:raise ValueError('Allowed data cache changed')
        saved=torch.load(path,map_location='cpu',weights_only=True)
        return ({k:v.to(device) for k,v in saved['tensors'].items()},
                {k:v.to(device) for k,v in saved['labels'].items()},saved['mean'].to(device),saved['std'].to(device))
    tensors,labels,mean,std=load_allowed(dataset,'cpu')
    atomic_save({'tensors':tensors,'labels':labels,'mean':mean,'std':std},path)
    write(meta,{'sha256':file_sha256(path),'allowed_splits':list(tensors),
                'label_splits':list(labels),'test_arrays_materialized':False,'created_utc':now()})
    return ({k:v.to(device) for k,v in tensors.items()},{k:v.to(device) for k,v in labels.items()},mean.to(device),std.to(device))


def register(config,freeze=False):
    out=ROOT/config['output'];sources={p:file_sha256(ROOT/p) for p in local_sources(NEW)};inputs={}
    for name in GRAIL_FILES:
        p='.cache/third_party/grail/grail-vision/'+name;sources[p]=file_sha256(ROOT/p)
    for name in ['results/go_no_go/PROTOCOL_go_no_go.md','results/go_no_go/brief_v2.txt',
                 'results/go_no_go/S5_user_clarification.txt']:
        sources[name]=file_sha256(ROOT/name)
    for ds in config['datasets']:
        for seed in config['seeds']:
            folder,_=source(ds,seed)
            for name in ['summary.json','quaternion/model.pt','quaternion/metrics.json','data.json','split_indices.npz']:
                p=(folder/name).relative_to(ROOT).as_posix();inputs[p]=file_sha256(ROOT/p)
        for name in [f'.cache/go_no_go/data/{ds}.pt',f'.cache/go_no_go/data/{ds}.json']:
            inputs[name]=file_sha256(ROOT/name)
    p='results/cifar_cnn/real/model.pt';inputs[p]=file_sha256(ROOT/p)
    definition={'config':config,'source_hashes':sources,'input_hashes':inputs,
        'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
                       'cuda':torch.version.cuda,'device':torch.cuda.get_device_name()},
        'official_grail_commit':config['official_grail_commit'],'test_inference':False,
        'phase':'E0','future_phases':'E1--E3/Track B retain these GO rules; numerical implementations freeze separately.'}
    path=out/'protocol.json'
    if path.exists() and read(path)!=definition:raise ValueError('E0 registered inputs/sources/config changed')
    if freeze and not path.exists():write(path,definition)
    return definition


def prepare(config):
    out=ROOT/config['output'];record={'started_utc':now(),'scientific_runs_started':False}
    try:
        test=subprocess.run([sys.executable,'-B','-m','pytest','-q','tests_torch/test_go_no_go.py'],
                            cwd=ROOT,capture_output=True,text=True)
        record['tests']={'returncode':test.returncode,'stdout':test.stdout,'stderr':test.stderr}
        print(test.stdout,flush=True)
        if test.returncode:raise RuntimeError('E0 prerequisite tests failed')
        with lock('compression_curve_runner.lock'),test_guard():
            if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
            record['allowed_data']={}
            for ds in config['datasets']:
                print('Preparing allowed rows only: '+ds,flush=True)
                tensors,labels,mean,std=cache_data(ds)
                record['allowed_data'][ds]={'images':{k:len(v) for k,v in tensors.items()},'label_splits':list(labels)}
                del tensors,labels,mean,std;gc.collect()
            seed_everything(2026)
            tensors,labels,mean,std=cache_data('cifar',config['device'])
            real=parent_model('cifar',2026,config['device'],'real')
            masks=[]
            for site in old.sites(real):
                layer,bn=old.producer(real,site);w=layer.out_channels
                masks.append(sorted(torch.argsort(bn.weight.detach().abs(),descending=True,stable=True)[:w//2].cpu().tolist()))
            bank=parent_bank(real,tensors,mean,std,config['fit_batch_size'],splits=('fit',))
            record['official_grail_actual_fit']=verify_official(real,masks,bank,config['ridge_alpha'])
            record['official_grail_actual_fit']['fit_images']=500
            print('Official GRAIL actual CNN6 weights: '+str(record['official_grail_actual_fit']['maximum_relative_weight_difference']),flush=True)
            del real,bank,tensors,labels,mean,std;gc.collect();torch.cuda.empty_cache()
            record['cuda_checks']=[]
            for ds in config['datasets']:
                seed_everything(2026)
                parent=parent_model(ds,2026,config['device'])
                for fraction in config['fractions']:
                    probe=plain(parent,bn_masks(parent,fraction))
                    channels=3 if ds=='cifar' else 4;size=32 if ds=='cifar' else 64
                    x=torch.randn(16,channels,size,size,device=config['device']);y=torch.arange(16,device=x.device)%10
                    audit=first_update_audit(probe,x,y,torch.optim.SGD(probe.parameters(),lr=.001))
                    record['cuda_checks'].append({'dataset':ds,'fraction':fraction,'checks':audit['checks'],
                                                  'real_parameters':sum(p.numel() for p in probe.parameters())})
                    del probe,x,y
                del parent;gc.collect();torch.cuda.empty_cache()
            definition=register(config,True)
            record.update(status='passed',completed_utc=now(),source_hashes=definition['source_hashes'])
            write(out/'readiness.json',record)
            write(out/'state.json',{'status':'ready_not_started','updated_utc':now()})
            report(config,'ready_not_started')
            print('READY E0; protocol frozen, no scientific pilot runs yet.',flush=True)
    except BaseException as exc:
        record.update(status='failed',exception=repr(exc),updated_utc=now())
        raise
    finally:
        path=out/'preparation_checks.json';old_records=read(path) if path.exists() else []
        write(path,old_records+[record])


def native_path(out,ds,seed,fraction,method):
    return out/'E0'/ds/f'seed_{seed}'/f'f_{round(1000*fraction):03d}'/method


def load_native(path,device):
    meta=read(path/'native.json')
    if file_sha256(path/'native.pt')!=meta['sha256']:raise ValueError('Native checkpoint drift')
    model=make_model(meta['compact_config'],meta['dataset'],'bn',meta['family']).to(device)
    model.load_state_dict(torch.load(path/'native.pt',map_location=device,weights_only=True)['model'])
    return model.eval(),meta


def report(config,status):
    out=ROOT/config['output'];rows=[read(p) for p in sorted((out/'E0').glob('*/seed_*/f_*/*/budget_*/result.json'))]
    decision=decide(rows,config['thresholds'])
    write(out/'summary.json',{'status':status,'phase':'E0','completed_runs':len(rows),'expected_E0_runs':378,
        'decisions':decision,'rows':rows,'remaining_phases':['E1','E2','E3','Track B (lower priority)'],
        'new_test_access':False,'updated_utc':now()})
    columns=['phase','dataset','architecture','seed','fraction','selection','method','repair_recipe','budget',
             'label_setting','validation_accuracy','validation_ce','CHECK_reconstruction_error',
             'projected_away_energy','real_parameters','wall_seconds','gpu_hours','run_id']
    with (out/'E0_runs.csv').open('w',newline='',encoding='utf-8') as handle:
        w=csv.DictWriter(handle,fieldnames=columns);w.writeheader()
        for r in rows:w.writerow({k:r.get(k) for k in columns})
    lines=['# Go/no-go pilot: user brief v2','',f'Status: {status}; E0 {len(rows)}/378 rows.','',
           '## Mechanical decisions','',json.dumps(decision,indent=2),'',
           'E1--E3 and Track B are not reported as completed by this E0 runner.',
           'PENDING is not a failed GO threshold. The final scientific decision belongs to the user.','',
           '## E0 measured validation outcomes','',
           '| Dataset | Seed | Removed/site | Method | Budget | Real params | Accuracy (%) | CE |',
           '|---|---:|---:|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['seed']} | {r['fraction']} | {r['method']} | {r['budget']} | {r['real_parameters']} | {100*r['validation_accuracy']:.2f} | {r['validation_ce']:.6f} |")
    lines+=['','## Verification and interpretation','',
        'Read readiness.json for official-class merged-weight verification and prerequisite tests.',
        'GRAIL-dense has a different physical budget; it is a reference, not an equal-size competitor.',
        'Positive ridge also changes retained GRAIL columns; legacy residual-only C_feat is not relabelled as GRAIL.',
        'FIT selects/fits without labels; CHECK reports local reconstruction only; no test loader or test prediction.',
        'Budgets1and3start separately with their own complete cosine schedules; fixed final epoch, no best selection.',
        'GPU-hours measure CUDA-device allocated wall time, not integrated GPU utilization.',
        'Existing parent/test history does not become a fresh blind holdout. See PROTOCOL_go_no_go.md and DEVIATIONS.md.','']
    (out/'REPORT_go_no_go.md').write_text('\n'.join(lines),encoding='utf-8')
    return rows


def run(config,smoke=False):
    out=ROOT/config['output']
    with lock('compression_curve_runner.lock'),test_guard():
        definition=register(config)
        if read(out/'readiness.json')['source_hashes']!=definition['source_hashes']:raise ValueError('Stale readiness')
        estimate_path=out/'compute_estimate.json'
        if not smoke:
            estimate=read(estimate_path)
            if not (out/'smoke.json').exists():raise RuntimeError('Complete smoke before the full sweep')
            if estimate.get('estimated_total_gpu_seconds',0)<=0:raise ValueError('Missing post-smoke full-pilot compute estimate')
            ceiling=2*estimate['estimated_total_gpu_seconds']
        else:ceiling=float('inf')
        usage_path=out/'E0_compute_usage.json'
        previous=read(usage_path).get('elapsed_seconds',0) if usage_path.exists() else 0
        started=time.perf_counter()
        def account():
            used=previous+time.perf_counter()-started
            write(usage_path,{'elapsed_seconds':used,'updated_utc':now(),'includes_smoke':True,
                             'note':'Allocated CUDA session wall time; preparation is recorded separately.'})
            return used
        def state(**fields):
            account()
            write(out/'state.json',{'status':'running','pid':os.getpid(),'phase':'E0',**fields,'updated_utc':now()})
        def stop():
            if (out/'STOP').exists():raise InterruptedError('STOP requested')
            if account()>ceiling:raise InterruptedError('Post-smoke 2x full-pilot compute limit exceeded; user review required')
        try:
            for ds in (['eurosat'] if smoke else config['datasets']):
                state(stage='loading_allowed_data',dataset=ds)
                tensors,labels,mean,std=cache_data(ds,config['device'])
                for seed in ([2026] if smoke else config['seeds']):
                    stop();seed_everything(seed)
                    parent=parent_model(ds,seed,config['device']);_,source_config=source(ds,seed)
                    bank=None
                    for fraction in ([.5] if smoke else config['fractions']):
                        masks=bn_masks(parent,fraction)
                        compact_config={**source_config,'quaternion_widths':[len(masks[i]) for i in (0,2,4)]}
                        for method in config['methods']:
                            stop();folder=native_path(out,ds,seed,fraction,method)
                            if not (folder/'native.json').exists():
                                if bank is None:
                                    state(stage='collecting_frozen_parent_FIT_CHECK',dataset=ds,seed=seed)
                                    bank=parent_bank(parent,tensors,mean,std,config['fit_batch_size'])
                                state(stage='compensation',dataset=ds,seed=seed,fraction=fraction,method=method)
                                start=time.perf_counter();seed_everything(seed)
                                diagnostic={}
                                if method in ('C_none','C_bn'):
                                    model=plain(parent,masks)
                                    if method=='C_bn':diagnostic['BN']=cumulative_bn(model,tensors['fit'],mean,std,config['fit_batch_size'])
                                elif method=='C_merge':model=feature_model(parent,masks,bank,config['ridge_alpha'],True)
                                elif method=='C_feat':model=feature_model(parent,masks,bank,config['ridge_alpha'])
                                elif method in ('GRAIL-dense','GRAIL+proj'):
                                    model,diagnostic=grail_model(parent,masks,bank,method=='GRAIL+proj',config['ridge_alpha'])
                                elif method=='C_direct':model,diagnostic=direct_model(parent,masks,bank,tensors,mean,std,config['ridge_alpha'],config['fit_batch_size'])
                                else:raise ValueError('Unknown E0 method')
                                local=reconstruction(model,parent,masks,bank,tensors,mean,std,config['fit_batch_size'])
                                atomic_save({'model':{n:v.detach().cpu() for n,v in model.state_dict().items()}},folder/'native.pt')
                                meta={'sha256':file_sha256(folder/'native.pt'),'dataset':ds,'family':'free' if method=='GRAIL-dense' else 'quaternion',
                                      'compact_config':compact_config,'masks':masks,'diagnostics':diagnostic,'CHECK':local,
                                      'native_wall_seconds':time.perf_counter()-start,'counts':describe(model)}
                                write(folder/'native.json',meta);del model;gc.collect();torch.cuda.empty_cache()
                            for budget in config['budgets']:
                                stop();target=folder/f'budget_{budget:03d}'
                                if (target/'result.json').exists():
                                    saved=read(target/'result.json')
                                    if file_sha256(target/'model.pt')!=saved['checkpoint_sha256']:raise ValueError('Completed E0 checkpoint drift')
                                    continue
                                state(stage='repair' if budget else 'native_evaluation',dataset=ds,seed=seed,fraction=fraction,method=method,budget=budget)
                                model,meta=load_native(folder,config['device']);start=time.perf_counter();counts={'attempted':0,'successful':0}
                                if budget:
                                    recipe={**config['repair'],'epochs':budget};original_adam=torch.optim.AdamW
                                    def construct(*args,**kwargs):
                                        optimizer=original_adam(*args,**kwargs)
                                        optimizer.register_step_post_hook(lambda *a:counts.__setitem__('successful',counts['successful']+1))
                                        return optimizer
                                    batches=(len(tensors['train'])+recipe['batch_size']-1)//recipe['batch_size']
                                    def forward_progress(module,args):
                                        if module.training:
                                            counts['attempted']+=1
                                            if counts['attempted']%batches==0:
                                                ep=counts['attempted']//batches
                                                state(stage='repair',dataset=ds,seed=seed,fraction=fraction,method=method,budget=budget,epoch=ep)
                                                print(f'E0 {ds} seed{seed} f{fraction} {method}: {ep}/{budget}',flush=True)
                                    hook=model.register_forward_pre_hook(forward_progress)
                                    try:
                                        with patch('src.finetuning.torch.optim.AdamW',construct):
                                            model,history=finetune(model,tensors,labels,mean,std,recipe,seed,evaluation_splits=('validation',))
                                    finally:hook.remove()
                                else:history=[]
                                score,logits=evaluate(model,tensors['validation'],labels['validation'],mean,std,config['repair']['batch_size'])
                                if bank is None:bank=parent_bank(parent,tensors,mean,std,config['fit_batch_size'])
                                local=reconstruction(model,parent,masks,bank,tensors,mean,std,config['fit_batch_size'])
                                atomic_save({'model':{n:v.detach().cpu() for n,v in model.state_dict().items()}},target/'model.pt')
                                atomic_save({'logits':torch.from_numpy(logits),'labels':labels['validation'].cpu()},target/'validation_logits.pt')
                                replicate=make_model(meta['compact_config'],ds,'bn',meta['family']).to(config['device'])
                                replicate.load_state_dict(torch.load(target/'model.pt',map_location=config['device'],weights_only=True)['model'])
                                replay,z=evaluate(replicate,tensors['validation'],labels['validation'],mean,std,config['repair']['batch_size'])
                                if replay!=score or not np.array_equal(z,logits):raise AssertionError('E0 final reload/logit replay failed')
                                projections=meta['diagnostics'] if method=='GRAIL+proj' else []
                                energy=sum(r.get('total_correction_squared_energy',0) for r in projections)
                                discarded=sum(r.get('projected_away_squared_energy',0) for r in projections)
                                elapsed=time.perf_counter()-start
                                row={'phase':'E0','dataset':ds,'architecture':'CNN6','seed':seed,'fraction':fraction,'selection':'S1',
                                    'method':method,'repair_recipe':'FT-low','budget':budget,'label_setting':'CE',
                                    'validation_accuracy':score['accuracy'],'validation_ce':score['cross_entropy'],
                                    'validation_correct':int((np.argmax(logits,1)==labels['validation'].cpu().numpy()).sum()),'validation_n':len(logits),
                                    'CHECK_reconstruction_error':local['pooled_mse'],'CHECK_per_site':local['per_site'],
                                    'projected_away_energy':discarded/energy if energy else None,
                                    'real_parameters':sum(p.numel() for p in model.parameters()),'wall_seconds':elapsed,'gpu_hours':elapsed/3600,
                                    'native_wall_seconds':meta['native_wall_seconds'],'history':history,'optimizer_counts':counts,
                                    'checkpoint_sha256':file_sha256(target/'model.pt'),'logits_sha256':file_sha256(target/'validation_logits.pt'),
                                    'run_id':target.relative_to(out).as_posix(),'final_epoch_primary':True,'reload_exact':True,'test_inference':False}
                                write(target/'result.json',row);report(config,'running')
                                print(f"DONE E0 {ds} seed{seed} f{fraction} {method} budget{budget}: {100*score['accuracy']:.2f}%",flush=True)
                                del model,replicate,logits,z;gc.collect();torch.cuda.empty_cache()
                    del parent,bank;gc.collect();torch.cuda.empty_cache()
                del tensors,labels,mean,std;gc.collect();torch.cuda.empty_cache()
            status='smoke_completed' if smoke else 'E0_completed';rows=report(config,status)
            if smoke:write(out/'smoke.json',{'status':'passed','runs':21,'elapsed_seconds':time.perf_counter()-started,
                'estimate_note':'Use measured native/repair costs for the full pilot estimate before starting the remaining sweep.','completed_utc':now()})
            expected=21 if smoke else 378
            audited=[r for r in rows if not smoke or (r['dataset']=='eurosat' and r['seed']==2026 and r['fraction']==.5)]
            if len(audited)!=expected:raise AssertionError('E0 completion row count mismatch')
            for r in audited:
                for filename,key in [('model.pt','checkpoint_sha256'),('validation_logits.pt','logits_sha256')]:
                    if file_sha256(out/r['run_id']/filename)!=r[key]:raise AssertionError('E0 artifact hash mismatch')
            register(config)
            write(out/('smoke_audit.json' if smoke else 'completion_audit_E0.json'),
                  {'status':'passed','checked_runs':len(audited),'artifact_hashes':2*len(audited),
                   'source_hashes':len(definition['source_hashes']),'input_hashes':len(definition['input_hashes']),
                   'completed_utc':now()})
            write(out/'state.json',{'status':status,'completed_E0_runs':len(rows),'updated_utc':now()})
        except BaseException as exc:
            status='paused' if isinstance(exc,InterruptedError) else 'failed';report(config,status)
            write(out/'state.json',{'status':status,'exception':repr(exc),'updated_utc':now()});raise
        finally:account()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare',action='store_true');modes.add_argument('--smoke',action='store_true');modes.add_argument('--run',action='store_true')
    args=parser.parse_args();config=read(ROOT/CONFIG);torch.set_num_threads(config['cpu_threads'])
    prepare(config) if args.prepare else run(config,args.smoke)
