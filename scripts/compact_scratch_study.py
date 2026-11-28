"""Check/freeze, then run six fresh exact compact Hamilton baselines."""
import argparse
from copy import deepcopy
import gc
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from scripts.grouping_repair_curve import data
from scripts.resnet_component_reassembly_pilot import read, write, now
from scripts.run_activation_queue import lock
from src.cnn_training import seed_everything, prepare_batch
from src.compact_scratch import fresh_model, trajectory
from src.data.cifar_cached import file_sha256
from src.grouping_repair_curve import discarded_update_audit, preserved_rng, checked_snapshot

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'configs/compact_scratch_study.json'
NEW = [CONFIG, 'src/compact_scratch.py', 'scripts/compact_scratch_study.py',
       'tests_torch/test_compact_scratch.py']


def register(config, freeze=False):
    parent = read(ROOT/config['parent_protocol'])
    sources, inputs = dict(parent['source_hashes']), dict(parent['input_hashes'])
    inputs[config['parent_protocol']] = file_sha256(ROOT/config['parent_protocol'])
    for name, digest in {**sources, **inputs}.items():
        if file_sha256(ROOT/name) != digest: raise ValueError('Frozen dependency changed: '+name)
    for p in NEW+['src/resnet_training.py', 'src/models/cifar_resnet.py', 'src/models/eurosat_cnn.py',
                  'src/models/cifar_cnn_torch.py', 'src/grouping_repair_curve.py',
                  'scripts/grouping_repair_curve.py']:
        sources[p] = file_sha256(ROOT/p)
    for ds in config['datasets']:
        baseline = read(ROOT/config['baselines'][ds])
        for key, value in config['training'][ds].items():
            if key in baseline and baseline[key] != value:
                raise ValueError('Scratch recipe not anchored to source: '+ds+'/'+key)
        inputs[config['baselines'][ds]] = file_sha256(ROOT/config['baselines'][ds])
        for seed in config['seeds']:
            folder = ROOT/'results/component_selection_study'/ds/f'seed_{seed}'/'models/unit_energy'
            for name in ('native.pt', 'native.json', 'result.json'):
                p = folder/name; inputs[p.relative_to(ROOT).as_posix()] = file_sha256(p)
    euro = ROOT/read(ROOT/config['baselines']['eurosat'])['data']
    metadata = read(euro/'data.json')
    for name, key in [('eurosat_nrgb.npz', 'arrays_sha256'), ('split_indices.npz', 'split_sha256')]:
        if file_sha256(euro/name) != metadata[key]: raise ValueError('Raw EuroSAT mismatch')
    for name in ('eurosat_nrgb.npz', 'split_indices.npz', 'data.json'):
        inputs[(euro/name).relative_to(ROOT).as_posix()] = file_sha256(euro/name)
    definition = {'config': config, 'source_hashes': sources, 'input_hashes': inputs,
        'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                        'numpy': np.__version__, 'cuda': torch.version.cuda},
        'official_test_evaluated': False, 'validation_previously_explored': True}
    out = ROOT/config['output']
    if (out/'protocol.json').exists() and read(out/'protocol.json') != definition:
        raise ValueError('Frozen scratch protocol changed')
    if freeze:
        write(out/'protocol.json', definition)
        lines = ['# Exact compact Hamilton networks trained from scratch', '']
        for key in ('hypothesis', 'scope', 'evaluation', 'checks', 'resume'):
            lines += ['## '+key.capitalize(), '', config[key], '']
        lines += ['Recipe: CIFAR SGD200ep (lr0.1, momentum0.9, five-epoch warmup, decay at100/150); EuroSAT AdamW50ep (lr0.001, epoch-wise cosine to0.00001). Initialization seed=source seed+120000; training/order/augmentation use source seed and recorded offsets. No pretrained tensors.', '',
                  'Cost: six models, 248100 attempted updates (3*200*375+3*50*154). Source-parent training and selection/repair costs are additional on the inheritance side; this is not compute-matched. Final checkpoint primary; minimum validation-CE checkpoint secondary, not a replacement after outcomes.', '',
                  'Prior art: '+', '.join(config['prior_art'])+'; canonical references.bib.', '']
        (out/'PROTOCOL.md').write_text('\n'.join(lines), encoding='utf-8')
    return definition


def load_fresh(config, dataset, seed, device):
    seed_everything(seed+config['initialization_seed_offset'])
    model = fresh_model(dataset, read(ROOT/config['baselines'][dataset]), config['hidden_widths'][dataset]).to(device).eval()
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count != config['expected_parameters'][dataset]: raise ValueError('Compact count changed')
    return model


def prepare(config):
    out = ROOT/config['output']; record = {'started_utc': now(), 'scientific_training': False}
    try:
        tests = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', NEW[-1]],
                               cwd=ROOT, capture_output=True, text=True)
        record['tests'] = {'returncode': tests.returncode, 'stdout': tests.stdout, 'stderr': tests.stderr}
        print(tests.stdout, flush=True)
        if tests.returncode: raise RuntimeError('Scratch tests failed')
        with lock('compression_curve_runner.lock'):
            if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
            torch.set_num_threads(config['cpu_threads'])
            record['free_disk_bytes'] = shutil.disk_usage(ROOT).free
            if record['free_disk_bytes'] < 2_000_000_000: raise RuntimeError('Insufficient disk')
            register(config)
            record['device'] = torch.cuda.get_device_name()
            record['architectures'], record['audits'], record['benchmark'] = [], {}, {}
            for ds in config['datasets']:
                tensors, labels, mean, std = data(config, ds, config['device'])
                for seed in config['seeds']:
                    model = load_fresh(config, ds, seed, config['device'])
                    path = ROOT/'results/component_selection_study'/ds/f'seed_{seed}'/'models/unit_energy/native.pt'
                    saved = torch.load(path, map_location='cpu', weights_only=True)['model']
                    shapes = {n:list(v.shape) for n,v in model.state_dict().items()}
                    if shapes != {n:list(v.shape) for n,v in saved.items()}: raise ValueError('Native architecture mismatch')
                    # Load only into a discarded replay copy; scratch model stays fresh.
                    replay = deepcopy(model); replay.load_state_dict(saved)
                    replica = load_fresh(config, ds, seed, config['device']); replica.load_state_dict(saved)
                    x = prepare_batch(tensors['validation'][:8], mean, std)
                    with torch.no_grad(): torch.testing.assert_close(replay(x), replica(x), rtol=0, atol=0)
                    record['architectures'].append({'dataset':ds, 'seed':seed,
                        'real_parameters':sum(p.numel() for p in model.parameters()),
                        'native_state_shapes_exact':True, 'loaded_native_forward_replay_exact':True,
                        'fresh_values_not_identical_to_native': any(not torch.equal(v.cpu(), saved[n]) for n,v in model.state_dict().items()),
                        'state_shapes':shapes})
                    if seed == config['seeds'][0]:
                        record['audits'][ds] = discarded_update_audit(model, tensors, labels, mean, std)
                        probe = deepcopy(model).train()
                        recipe = config['training'][ds]
                        optimizer = (torch.optim.SGD(probe.parameters(), lr=.01, momentum=.9) if ds=='cifar10'
                                     else torch.optim.AdamW(probe.parameters(), lr=.001))
                        scaler = torch.amp.GradScaler('cuda', enabled=True)
                        xx = prepare_batch(tensors['train'][:128], mean, std); yy = labels['train'][:128]
                        times = []
                        for i in range(8):
                            torch.cuda.synchronize(); start = time.perf_counter()
                            optimizer.zero_grad(set_to_none=True)
                            with torch.amp.autocast('cuda'):
                                loss = torch.nn.functional.cross_entropy(probe(xx), yy)
                            if not bool(torch.isfinite(loss)): raise RuntimeError('Nonfinite discarded benchmark')
                            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                            torch.cuda.synchronize()
                            if i>=3: times.append(time.perf_counter()-start)
                        batch_seconds = sum(times)/len(times)
                        record['benchmark'][ds] = {'batch_seconds':batch_seconds,
                            'estimated_epoch_seconds_training_only':batch_seconds*((len(tensors['train'])+127)//128),
                            'epochs_each':recipe['epochs'], 'train_images':len(tensors['train'])}
                        del probe, optimizer, scaler, xx, yy
                    del model, saved, replay, replica, x
                del tensors, labels, mean, std
                gc.collect(); torch.cuda.empty_cache()
            definition = register(config, freeze=True)
            record.update(status='passed', completed_utc=now(),
                          registered_unique_hashes=len(set(definition['source_hashes'])|set(definition['input_hashes'])))
            record['estimated_training_only_seconds'] = sum(v['estimated_epoch_seconds_training_only']*v['epochs_each']*3
                                                            for v in record['benchmark'].values())
            write(out/'readiness.json', record)
            if not (out/'state.json').exists(): write(out/'state.json', {'status':'ready_not_started', 'updated_utc':now()})
            print('READY '+str(record['estimated_training_only_seconds'])+' estimated training seconds', flush=True)
    except BaseException as exc:
        record.update(status='failed', exception=repr(exc), updated_utc=now())
        write(out/'development_checks.json', record)
        raise


def report(config, status):
    out = ROOT/config['output']
    rows = [read(p) for p in sorted(out.glob('*/seed_*/result.json'))]
    means = []
    for ds in config['datasets']:
        subset = [r for r in rows if r['dataset']==ds]
        if subset:
            means.append({'dataset':ds, 'completed':len(subset),
                **{m:sum(r['snapshots'][-1]['metrics']['validation'][m] for r in subset)/len(subset)
                   for m in ('accuracy', 'cross_entropy')}})
    write(out/'summary.json', {'status':status, 'completed_models':len(rows), 'expected_models':6,
        'results':rows, 'descriptive_final_means':means, 'official_test_evaluated':False, 'updated_utc':now()})
    lines = ['# Exact compact Hamilton scratch baselines', '', 'Status: '+status, '',
        '## Measured results', '',
        '| Setting | Seed | Final epoch | Final val accuracy (%) | Final CE | Secondary selected epoch | Secondary val accuracy (%) | Successful/attempted |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        m=r['snapshots'][-1]['metrics']['validation']; s=r['secondary_selected']; c=r['optimizer_counts']
        lines.append(f"|{r['dataset']}|{r['seed']}|{r['config']['epochs']}|{100*m['accuracy']:.2f}|{m['cross_entropy']:.6f}|{s['epoch']}|{100*s['metrics']['validation']['accuracy']:.2f}|{c['successful']}/{c['attempted']}|")
    lines += ['', '## Interpretation limits', '', config['evaluation'], '', config['scope'], '']
    (out/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    return rows


def run(config):
    out = ROOT/config['output']; ready = read(out/'readiness.json')
    if ready['status']!='passed': raise ValueError('Scratch preflight not passed')
    register(config)
    torch.set_num_threads(config['cpu_threads'])
    with lock('compression_curve_runner.lock'):
        def state(**fields): write(out/'state.json', {'status':'running','pid':os.getpid(),**fields,'updated_utc':now()})
        try:
            for ds in config['datasets']:
                tensors, labels, mean, std = data(config, ds, config['device'])
                for seed in config['seeds']:
                    if (out/'STOP').exists(): raise InterruptedError('STOP requested')
                    state(dataset=ds, seed=seed, stage='initializing')
                    model = load_fresh(config, ds, seed, config['device'])
                    def reload_model(path):
                        replica = load_fresh(config, ds, seed, config['device'])
                        replica.load_state_dict(torch.load(path,map_location=config['device'],weights_only=True)['model'])
                        return replica.eval()
                    def progress(row, counts):
                        state(dataset=ds, seed=seed, stage='training', epoch=row['epoch'],
                              total_epochs=config['training'][ds]['epochs'], validation=row['validation'], optimizer_counts=counts,
                              epoch_seconds=row['epoch_seconds_including_evaluation'])
                        print(f"SCRATCH {ds} seed{seed}: {row['epoch']}/{config['training'][ds]['epochs']} val={100*row['validation']['accuracy']:.2f}% ({row['epoch_seconds_including_evaluation']:.1f}s)",flush=True)
                    folder=out/ds/f'seed_{seed}'
                    result=trajectory(model,reload_model,tensors,labels,mean,std,config['training'][ds],seed,
                                      folder,config['snapshots'][ds],out/'STOP',progress)
                    if result is None: raise InterruptedError('STOP requested')
                    result.update(dataset=ds, initialization_seed=seed+config['initialization_seed_offset'],
                                  architecture_hidden_widths=config['hidden_widths'][ds])
                    write(folder/'result.json',result); report(config,'running')
                    del model; gc.collect(); torch.cuda.empty_cache()
                del tensors,labels,mean,std; gc.collect(); torch.cuda.empty_cache()
            rows=report(config,'completed'); definition=register(config)
            artifacts=0
            for r in rows:
                folder=out/r['dataset']/f"seed_{r['seed']}"
                for s in [*(f'epoch_{ep:03d}' for ep in r['snapshot_epochs']), 'selected_validation_ce']:
                    checked_snapshot(folder/s); artifacts+=2
            write(out/'completion_audit.json',{'status':'passed','models':len(rows),'snapshot_artifacts':artifacts,
                'source_input_hashes':len(set(definition['source_hashes'])|set(definition['input_hashes'])),'updated_utc':now()})
            write(out/'state.json',{'status':'completed','completed_models':len(rows),'updated_utc':now()})
        except BaseException as exc:
            report(config,'paused' if isinstance(exc,InterruptedError) else 'failed')
            write(out/'state.json',{'status':'paused' if isinstance(exc,InterruptedError) else 'failed',
                                  'exception':repr(exc),'updated_utc':now()})
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--prepare',action='store_true'); parser.add_argument('--run',action='store_true')
    args=parser.parse_args(); cfg=read(ROOT/CONFIG)
    if args.prepare: prepare(cfg)
    elif args.run: run(cfg)
    else: parser.error('Specify --prepare or --run')
