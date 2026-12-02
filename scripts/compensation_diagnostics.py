"""Validation-only D1--D4; frozen-parent diagnostics, no gates or lambda selection."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import csv
import gc
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from scripts.go_no_go_e0 import (ROOT, read, write, now, source, parent_model,
    cache_data, native_path, load_native, register)
from scripts.cifar_grouping_severity import local_sources
from scripts.run_activation_queue import lock
from src.cnn_training import seed_everything, evaluate, first_update_audit
from src.data.cifar_cached import file_sha256
from src.go_no_go_data import test_guard
from src.go_no_go_resilient_io import sharing_retry
from src.go_no_go_training import repair
from src.go_no_go_compensation import parent_bank, bn_masks, grail_model
from src.compression import multilayer as old
from src.compensation_diagnostics import (logits_metrics, fit_direct, project_consumers,
    weight_stats, validation_modes, record_first_epoch_losses)
from src.trainable_map_repair import atomic_save

CONFIG = 'configs/compensation_diagnostics.json'
OLD = ROOT/'results/go_no_go'
METHODS = ['C_none', 'C_bn', 'C_merge', 'GRAIL-dense', 'GRAIL+proj', 'C_feat', 'C_direct']
REPLAY_METHODS = ['C_direct', 'GRAIL+proj', 'C_none']


def table(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def old_folder(ds, seed, fraction, method, budget):
    if budget in (0, 3):
        return native_path(OLD, ds, seed, fraction, method)/f'budget_{budget:03d}'
    return OLD/'E2'/ds/f'seed_{seed}'/f'f_{round(1000*fraction):03d}'/('S1_'+method+'_FT-low')/f'budget_{budget:03d}'


def checked_old(ds, seed, fraction, method, budget):
    folder = old_folder(ds, seed, fraction, method, budget)
    row = read(folder/'result.json')
    # E2 aliases carry the original artifact path.
    artifact = OLD/row.get('artifact_run_id', row['run_id'])
    for filename, key in [('model.pt', 'checkpoint_sha256'), ('validation_logits.pt', 'logits_sha256')]:
        if file_sha256(artifact/filename) != row[key]:
            raise ValueError('Original artifact changed: '+str(artifact/filename))
    return row, artifact


def assert_state_equal(model, reference, label):
    actual, expected = model.state_dict(), reference.state_dict() if hasattr(reference, 'state_dict') else reference
    if actual.keys() != expected.keys() or any(not torch.equal(v.cpu(), expected[k].cpu()) for k, v in actual.items()):
        raise AssertionError('Bitwise model replay failed: '+label)


def archived_logits(ds, seed, fraction, method, budget=0):
    row, folder = checked_old(ds, seed, fraction, method, budget)
    return torch.load(folder/'validation_logits.pt', map_location='cpu', weights_only=True)['logits']


def inference_logits(model, tensors, labels, mean, std):
    _, logits = evaluate(model, tensors['validation'], labels['validation'], mean, std, 128)
    return torch.as_tensor(logits)


def pin(config, freeze=False):
    base = register(read(ROOT/'configs/go_no_go_e0.json'))
    previous = read(OLD/'followup_protocol.json')
    sources = {**base['source_hashes'], **previous['source_hashes']}
    for path, digest in sources.items():
        if file_sha256(ROOT/path) != digest:
            raise ValueError('Frozen source changed: '+path)
    names = local_sources([CONFIG, 'scripts/compensation_diagnostics.py',
        'src/compensation_diagnostics.py', 'tests_torch/test_compensation_diagnostics.py'])
    sources.update({p: file_sha256(ROOT/p) for p in names})
    protocol = 'results/compensation_diagnostics/PROTOCOL.md'
    sources[protocol] = file_sha256(ROOT/protocol)
    definition = {'config': config, 'source_hashes': sources, 'input_hashes': base['input_hashes'],
        'original_protocol_sha256': file_sha256(OLD/'protocol.json'),
        'original_followup_sha256': file_sha256(OLD/'followup_protocol.json'),
        'environment': {'python': platform.python_version(), 'torch': torch.__version__,
            'numpy': np.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()},
        'test_access': False, 'validation_selection': False}
    path = ROOT/config['output']/'protocol.json'
    if path.exists() and read(path) != definition:
        raise ValueError('Diagnostic source/configuration/input drift; add a new adapter')
    if freeze and not path.exists():
        write(path, definition)
    return definition


def d1(config):
    out = ROOT/config['output']
    rows, triggers = [], []
    for ds in config['datasets']:
        for fraction in (.25, .5, .75):
            for seed in config['seeds']:
                per_seed = {}
                for method in METHODS:
                    original, path = checked_old(ds, seed, fraction, method, 0)
                    saved = torch.load(path/'validation_logits.pt', map_location='cpu', weights_only=True)
                    metrics = logits_metrics(saved['logits'], saved['labels'])
                    if metrics['correct'] != original['validation_correct'] or abs(metrics['ce']-original['validation_ce']) > 1e-6:
                        raise AssertionError('Saved-logit metric reconstruction failed')
                    row = {'dataset': ds, 'fraction': fraction, 'seed': seed, 'method': method,
                        **metrics, 'original_ce': original['validation_ce'], 'logits_sha256': original['logits_sha256']}
                    rows.append(row)
                    per_seed[method] = row
                if per_seed['GRAIL+proj']['correct'] < per_seed['C_none']['correct']:
                    triggers.append({'dataset': ds, 'fraction': fraction, 'seed': seed})
            for method in METHODS:
                part = [r for r in rows if r['dataset']==ds and r['fraction']==fraction and r['method']==method and r['seed']!='mean']
                rows.append({'dataset': ds, 'fraction': fraction, 'seed': 'mean', 'method': method,
                    'accuracy': float(np.mean([r['accuracy'] for r in part])),
                    'ce': float(np.mean([r['ce'] for r in part])), 'n': len(part)*1000})
    table(out/'D1_zero_epoch.csv', rows)
    write(out/'D1_audit.json', {'status': 'passed', 'per_seed_rows': 126, 'mean_rows': 42,
        'forward_passes': 0, 'training_runs': 0, 'D2b_trigger_cases': triggers, 'test_access': False})
    print('D1 complete: 126 seed rows +42 means; D2b cases='+str(len(triggers)), flush=True)
    return triggers


@contextmanager
def awake():
    import ctypes
    result = ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    if result == 0:
        raise OSError('Windows keep-awake request failed')
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


class Worker:
    def __init__(self, config):
        self.config, self.out = config, ROOT/config['output']
        self.started = time.perf_counter()
        path = self.out/'compute_usage.json'
        self.previous = read(path)['allocated_seconds'] if path.exists() else 0

    def state(self, **fields):
        if (self.out/'STOP').exists():
            raise InterruptedError('Diagnostic STOP requested')
        write(self.out/'compute_usage.json', {'allocated_seconds': self.previous+time.perf_counter()-self.started,
            'updated_utc': now(), 'note': 'Allocated session wall time, not integrated utilization'})
        write(self.out/'state.json', {'pid': os.getpid(), 'status': 'running', 'updated_utc': now(), **fields})

    def d2(self, ds, seed, fraction, tensors, labels, mean, std, parent, bank, triggers):
        target = self.out/'runs'/'D2'/ds/str(seed)/str(fraction)
        if (target/'result.json').exists():
            return
        self.state(diagnostic='D2', dataset=ds, seed=seed, fraction=fraction)
        native = native_path(OLD, ds, seed, fraction, 'C_none')
        model, meta = load_native(native, self.config['device'])
        before = deepcopy(model.state_dict())
        baseline_logits = inference_logits(model, tensors, labels, mean, std)
        if not torch.equal(baseline_logits, archived_logits(ds, seed, fraction, 'C_none')):
            raise AssertionError('Native C_none inference differs from archived logits')
        identity = project_consumers(model)
        assert_state_equal(model, before, 'D2a C_none projection')
        if not torch.equal(inference_logits(model, tensors, labels, mean, std), baseline_logits):
            raise AssertionError('D2a logits changed')
        rows = [{**r, 'dataset': ds, 'seed': seed, 'fraction': fraction, 'logits_identical': True} for r in identity]
        attribution = []
        if {'dataset':ds, 'seed':seed, 'fraction':fraction} in triggers:
            dense, _ = grail_model(parent, meta['masks'], bank, False, self.config['grail_alpha'])
            projected, _ = grail_model(parent, meta['masks'], bank, True, self.config['grail_alpha'])
            for method, probe in [('GRAIL-dense',dense), ('GRAIL+proj',projected)]:
                original, _ = load_native(native_path(OLD,ds,seed,fraction,method), self.config['device'])
                assert_state_equal(probe, original, 'D2b regenerated '+method)
                if not torch.equal(inference_logits(probe,tensors,labels,mean,std), archived_logits(ds,seed,fraction,method)):
                    raise AssertionError('D2b regenerated inference mismatch')
            def score(probe, kind, selected):
                metrics = logits_metrics(inference_logits(probe,tensors,labels,mean,std),labels['validation'].cpu())
                attribution.append({'dataset':ds,'seed':seed,'fraction':fraction,'variant':kind,
                    'projected_sites':','.join(map(str,selected)), **metrics})
            score(model, 'C_none', [])
            score(dense, 'dense', [])
            score(projected, 'all_projected', list(range(5)))
            cumulative = deepcopy(dense)
            for i, site in enumerate(old.sites(dense)[:-1]):
                hybrid = deepcopy(dense)
                old._set_consumer(hybrid, site, deepcopy(old.consumer(projected,site)))
                score(hybrid, 'single_projection', [i])
                old._set_consumer(cumulative, site, deepcopy(old.consumer(projected,site)))
                score(cumulative, 'cumulative_projection', list(range(i+1)))
            if not torch.equal(inference_logits(cumulative,tensors,labels,mean,std), archived_logits(ds,seed,fraction,'GRAIL+proj')):
                raise AssertionError('D2b full hybrid mismatch')
        write(target/'result.json', {'identity':rows, 'attribution':attribution, 'status':'passed'})

    def d3(self, ds, seed, fraction, tensors, labels, mean, std, parent, bank):
        target = self.out/'runs'/'D3'/ds/str(seed)/str(fraction)
        masks = bn_masks(parent, fraction)
        if not (target/'conditioning.json').exists():
            self.state(diagnostic='D3a', dataset=ds, seed=seed, fraction=fraction)
            replay, audit = fit_direct(parent,masks,bank,tensors,mean,std,.001, conditioning=True)
            original, _ = load_native(native_path(OLD,ds,seed,fraction,'C_direct'),self.config['device'])
            assert_state_equal(replay,original,'D3a native C_direct')
            rows = []
            for weights, fit in zip(weight_stats(replay,parent,masks),audit['direct_fits']):
                rows.append({'dataset':ds,'seed':seed,'fraction':fraction, **fit, **weights})
            write(target/'conditioning.json', {'status':'passed','rows':rows,'native_replay_exact':True})
        if not (target/'modes.json').exists():
            rows = []
            for method in REPLAY_METHODS:
                self.state(diagnostic='D3b', dataset=ds, seed=seed, fraction=fraction, method=method)
                model, _ = load_native(native_path(OLD,ds,seed,fraction,method),self.config['device'])
                for bn, aug in [(False,False),(True,False),(False,True),(True,True)]:
                    metrics = validation_modes(model,tensors['validation'],labels['validation'],mean,std,seed,
                        self.config['validation_batch_size'],bn,aug)
                    rows.append({'dataset':ds,'seed':seed,'fraction':fraction,'method':method,
                        'bn_train':bn,'training_augmentation':aug, **metrics})
            write(target/'modes.json', {'rows':rows})
        for method in REPLAY_METHODS:
            for budget in (3,30):
                self.trace(ds,seed,fraction,method,budget,tensors,labels,mean,std,target)

    def trace(self,ds,seed,fraction,method,budget,tensors,labels,mean,std,target):
        path = target/method/str(budget)
        if (path/'result.json').exists():
            return
        self.state(diagnostic='D3c',dataset=ds,seed=seed,fraction=fraction,method=method,budget=budget)
        model, _ = load_native(native_path(OLD,ds,seed,fraction,method),self.config['device'])
        recipe = {**read(ROOT/'configs/go_no_go_e0.json')['repair'],'epochs':budget}
        batches = (len(tensors['train'])+recipe['batch_size']-1)//recipe['batch_size']
        stop = path/'FIRST_EPOCH_STOP'
        if stop.exists():
            stop.unlink()
        # Replay traces restart from native if interrupted; full training sweep resumes instead.
        checkpoint = path/'trace_last.pt'
        if checkpoint.exists():
            checkpoint.unlink()
        def progress(row, counts):
            self.state(diagnostic='D3c',dataset=ds,seed=seed,fraction=fraction,method=method,budget=budget,epoch=row['epoch'])
            if budget==30 and row['epoch']==1:
                stop.write_text('Requested first epoch completed; horizon remains 30.\n',encoding='utf-8')
        with record_first_epoch_losses(model,batches,self.config['loss_log_interval']) as losses:
            model, history, counts, done = repair(model,tensors,labels,mean,std,recipe,seed,checkpoint,
                stop if budget==30 else self.out/'STOP',progress)
        reference, folder = checked_old(ds,seed,fraction,method,budget)
        expected = reference['history'][0]
        actual = history[0]
        keys = ['train_augmented_loss','train_augmented_accuracy','learning_rate_end','validation']
        if any(actual[k]!=expected[k] for k in keys):
            write(path/'replay_failure.json', {'actual':actual,'expected':expected})
            raise AssertionError('First epoch differs from original recipe; trace is not exact')
        if budget==3:
            assert_state_equal(model,torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['model'],'D3c full 3 epochs')
            if not torch.equal(inference_logits(model,tensors,labels,mean,std),archived_logits(ds,seed,fraction,method,3)):
                raise AssertionError('D3c full 3 epoch logits mismatch')
        rows = [{'dataset':ds,'seed':seed,'fraction':fraction,'method':method,'budget':budget,
            'provenance':'exact_recipe_replay', **r} for r in losses]
        write(path/'result.json', {'rows':rows,'first_epoch_metrics_exact':True,
            'full_three_epoch_state_exact':budget==3,'history':history,'optimizer_counts':counts})
        print(f'D3c {ds} seed{seed} f{fraction} {method} horizon{budget}: exact replay',flush=True)

    def sweep(self,ds,seed,fraction,parent,bank,tensors,labels,mean,std):
        masks = bn_masks(parent,fraction)
        for center, alphas, budgets in [('grail',self.config['ridge_alphas'],self.config['budgets']),
                ('zero',self.config['zero_center_alphas'],self.config['zero_center_budgets'])]:
            for alpha in alphas:
                base = self.out/'runs'/'D4'/ds/str(seed)/str(fraction)/center/str(alpha)
                if center=='grail' and alpha==.001:
                    for budget in budgets:
                        path = base/str(budget)/'result.json'
                        if path.exists():
                            continue
                        original, folder = checked_old(ds,seed,fraction,'C_direct',budget)
                        write(path,{'dataset':ds,'seed':seed,'fraction':fraction,'center':center,'alpha':alpha,
                            'budget':budget,'accuracy':original['validation_accuracy'],'ce':original['validation_ce'],
                            'reused_original':True,'source':str(folder.relative_to(ROOT)),
                            'logits_sha256':original['logits_sha256'],'checkpoint_sha256':original['checkpoint_sha256']})
                    continue
                native = base/'native.pt'
                if not native.exists():
                    self.state(diagnostic='D4_fit',dataset=ds,seed=seed,fraction=fraction,center=center,alpha=alpha)
                    model, audit = fit_direct(parent,masks,bank,tensors,mean,std,alpha,center,
                        self.config['grail_alpha'],self.config['fit_batch_size'])
                    atomic_save({'model':{k:v.cpu() for k,v in model.state_dict().items()}},native)
                    write(base/'native.json', {'sha256':file_sha256(native),'audit':audit,
                        'weight_stats':weight_stats(model,parent,masks)})
                if file_sha256(native)!=read(base/'native.json')['sha256']:
                    raise ValueError('D4 native checkpoint drift')
                for budget in budgets:
                    path = base/str(budget)
                    if (path/'result.json').exists():
                        continue
                    template, _ = load_native(native_path(OLD,ds,seed,fraction,'C_none'),self.config['device'])
                    template.load_state_dict(torch.load(native,map_location=self.config['device'],weights_only=True)['model'])
                    history, counts = [], {'attempted':0,'successful':0}
                    started = time.perf_counter()
                    def progress(row,counts):
                        self.state(diagnostic='D4_repair',dataset=ds,seed=seed,fraction=fraction,
                            center=center,alpha=alpha,budget=budget,epoch=row['epoch'])
                        print(f'D4 {ds} seed{seed} f{fraction} {center} a{alpha}: {row["epoch"]}/{budget}',flush=True)
                    self.state(diagnostic='D4_repair',dataset=ds,seed=seed,fraction=fraction,center=center,alpha=alpha,budget=budget)
                    if budget:
                        recipe={**read(ROOT/'configs/go_no_go_e0.json')['repair'],'epochs':budget}
                        template,history,counts,done=repair(template,tensors,labels,mean,std,recipe,seed,
                            path/'last.pt',self.out/'STOP',progress)
                        if not done:
                            raise InterruptedError('D4 repair paused; completed epoch retained')
                    logits=inference_logits(template,tensors,labels,mean,std)
                    metrics=logits_metrics(logits,labels['validation'].cpu())
                    atomic_save({'model':{k:v.cpu() for k,v in template.state_dict().items()}},path/'model.pt')
                    atomic_save({'logits':logits,'labels':labels['validation'].cpu()},path/'validation_logits.pt')
                    row={'dataset':ds,'seed':seed,'fraction':fraction,'center':center,'alpha':alpha,
                        'budget':budget,**metrics,'history':history,'optimizer_counts':counts,
                        'wall_seconds':time.perf_counter()-started,'reused_original':False,
                        'checkpoint_sha256':file_sha256(path/'model.pt'),
                        'logits_sha256':file_sha256(path/'validation_logits.pt')}
                    write(path/'result.json',row)
                    self.export()
                    del template

    def export(self):
        d2=[read(p) for p in sorted((self.out/'runs'/'D2').glob('*/*/*/result.json'))]
        table(self.out/'D2_identity.csv',[r for p in d2 for r in p['identity']])
        table(self.out/'D2_site_projection.csv',[r for p in d2 for r in p['attribution']])
        for filename,key,destination in [('conditioning.json','rows','D3_conditioning.csv'),('modes.json','rows','D3_validation_modes.csv')]:
            rows=[r for p in sorted((self.out/'runs'/'D3').glob('*/*/*/'+filename)) for r in read(p)[key]]
            table(self.out/destination,rows)
        traces=[r for p in sorted((self.out/'runs'/'D3').glob('*/*/*/*/*/result.json')) for r in read(p)['rows']]
        table(self.out/'D3_first_epoch_losses.csv',traces)
        sweep=[read(p) for p in sorted((self.out/'runs'/'D4').glob('*/*/*/*/*/*/result.json'))]
        table(self.out/'D4_all_endpoints.csv',[{k:v for k,v in r.items() if k not in ('history','optimizer_counts')} for r in sweep])
        curves=[]
        for r in sweep:
            if r['budget']!=0:
                continue
            key=['dataset','seed','fraction','center','alpha']
            last=next((s for s in sweep if s['budget']==30 and all(s[k]==r[k] for k in key)),None)
            if last:
                curves.append({**{k:r[k] for k in key},'accuracy_0':r['accuracy'],'accuracy_30':last['accuracy'],
                    'ce_0':r['ce'],'ce_30':last['ce']})
        table(self.out/'D4_tradeoff_per_seed.csv',curves)
        means=[]
        for ds in self.config['datasets']:
            for fraction in self.config['fractions']:
                for center,alphas in [('grail',self.config['ridge_alphas']),('zero',self.config['zero_center_alphas'])]:
                    for alpha in alphas:
                        part=[r for r in curves if (r['dataset'],r['fraction'],r['center'],r['alpha'])==(ds,fraction,center,alpha)]
                        if len(part)==3:
                            means.append({'dataset':ds,'fraction':fraction,'center':center,'alpha':alpha,'seeds':3,
                                **{k:float(np.mean([r[k] for r in part])) for k in ['accuracy_0','accuracy_30','ce_0','ce_30']}})
        table(self.out/'D4_tradeoff_means.csv',means)
        write(self.out/'progress.json',{'D2_cases':len(d2),'D3_trace_rows':len(traces),'D4_endpoints':len(sweep),
            'D4_expected_endpoints':228,'D4_complete_seed_curves':len(curves),'updated_utc':now(),
            'test_access':False,'lambda_selected':False})


def prepare(config):
    with lock('compression_curve_runner.lock'),test_guard():
        seed_everything(2026)
        checks=[]
        for ds in config['datasets']:
            model=parent_model(ds,2026,config['device'])
            x=torch.randn(8,3 if ds=='cifar' else 4,32 if ds=='cifar' else 64,
                32 if ds=='cifar' else 64,device=config['device'])
            y=torch.arange(8,device=x.device)%10
            checks.append({'dataset':ds,**first_update_audit(model,x,y,torch.optim.SGD(model.parameters(),lr=.001))})
        definition=pin(config,True)
        write(ROOT/config['output']/'readiness.json',{'status':'passed','gradient_update_checks':checks,
            'source_count':len(definition['source_hashes']),'created_utc':now(),'scientific_runs_started':False})


def run(config, stages):
    out=ROOT/config['output']
    with lock('compression_curve_runner.lock'),test_guard(),awake(),sharing_retry(out):
        pin(config)
        if not (out/'protocol.json').exists() or read(out/'readiness.json')['status']!='passed':
            raise RuntimeError('Prepare and freeze diagnostics first')
        triggers=d1(config)
        worker=Worker(config)
        try:
            for ds in config['datasets']:
                tensors,labels,mean,std=cache_data(ds,config['device'])
                for seed in config['seeds']:
                    seed_everything(seed)
                    parent=parent_model(ds,seed,config['device'])
                    bank=parent_bank(parent,tensors,mean,std,config['fit_batch_size'],splits=('fit',))
                    if 'checks' in stages:
                        for fraction in (.25,.5,.75):
                            worker.d2(ds,seed,fraction,tensors,labels,mean,std,parent,bank,triggers)
                        for fraction in config['fractions']:
                            worker.d3(ds,seed,fraction,tensors,labels,mean,std,parent,bank)
                        worker.export()
                    if 'sweep' in stages:
                        for fraction in config['fractions']:
                            prerequisite=out/'runs'/'D3'/ds/str(seed)/str(fraction)/'conditioning.json'
                            if not prerequisite.exists() or not read(prerequisite)['native_replay_exact']:
                                raise RuntimeError('D3 exact native replay is required before D4 reuse')
                            worker.sweep(ds,seed,fraction,parent,bank,tensors,labels,mean,std)
                    del parent,bank
                    gc.collect();torch.cuda.empty_cache()
                del tensors,labels,mean,std
                gc.collect();torch.cuda.empty_cache()
            worker.export()
            worker.state(diagnostic='finished_requested_stages')
            write(out/'state.json',{'status':'completed','stages':stages,'updated_utc':now(),'test_access':False})
        except BaseException as exc:
            worker.export()
            write(out/'state.json',{'status':'interrupted' if isinstance(exc,InterruptedError) else 'failed',
                'exception':repr(exc),'updated_utc':now(),'test_access':False})
            raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--d1',action='store_true')
    parser.add_argument('--stages',nargs='+',choices=['checks','sweep'],default=['checks','sweep'])
    args=parser.parse_args()
    config=read(ROOT/CONFIG)
    torch.set_num_threads(config['cpu_threads'])
    if args.prepare:
        prepare(config)
    elif args.run:
        run(config,args.stages)
    elif args.d1:
        with test_guard():
            d1(config)
    else:
        parser.error('Choose --prepare, --run or --d1')


if __name__=='__main__':
    main()
