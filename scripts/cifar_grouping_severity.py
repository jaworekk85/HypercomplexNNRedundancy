"""Prepare/freeze and run an 18-model fixed-site CIFAR compression pilot."""
import argparse
import ast
from copy import deepcopy
import gc
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from scripts.grouping_mechanism_study import parent_folder, save_block, restore_block
from scripts.resnet_component_reassembly_pilot import (read, write, now, make_model,
    load_data, collect_source, checked_pack, save_model, assert_replay, Paused)
from scripts.run_activation_queue import lock
from src.cnn_training import seed_everything, evaluate, prepare_batch
from src.compression.grouping_severity import (assignments, skeleton, load_compact,
                                               ridge_penalty, fit_block, contrasts)
from src.data.cifar_cached import file_sha256
from src.grouping_repair_curve import (trajectory, discarded_update_audit,
                                       checked_snapshot, preserved_rng)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'configs/cifar_grouping_severity.json'
NEW = [CONFIG, 'scripts/cifar_grouping_severity.py', 'src/compression/grouping_severity.py',
       'tests_torch/test_grouping_severity.py']


def local_sources(paths):
    """Pin transitive local imports, including function-local imports."""
    pending, found = list(paths), set()
    while pending:
        name = pending.pop()
        if name in found:
            continue
        found.add(name)
        if not name.endswith('.py'):
            continue
        tree = ast.parse((ROOT/name).read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            modules = ([node.module] if isinstance(node, ast.ImportFrom) else
                       [n.name for n in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                if not module or module.split('.')[0] not in ('src', 'scripts', 'tests_torch'):
                    continue
                candidate = module.replace('.', '/') + '.py'
                if (ROOT/candidate).is_file():
                    pending.append(candidate)
    return found


def register(config, freeze=False):
    previous = read(ROOT/config['parent_protocol'])
    sources, inputs = dict(previous['source_hashes']), dict(previous['input_hashes'])
    inputs[config['parent_protocol']] = file_sha256(ROOT/config['parent_protocol'])
    for seed in config['seeds']:
        folder = parent_folder(seed)
        if file_sha256(folder/'model.pt') != read(folder/'metrics.json')['checkpoint_sha256']:
            raise ValueError('Changed source parent: ' + str(seed))
        for name in ('model.pt', 'metrics.json'):
            path = (folder/name).relative_to(ROOT).as_posix()
            inputs[path] = file_sha256(ROOT/path)
    baseline = read(ROOT/config['baseline_config'])
    for name in [config['baseline_config'], baseline['split_source'], baseline['data_statistics'], baseline['archive']]:
        inputs[name] = file_sha256(ROOT/name)
    for name, digest in {**sources, **inputs}.items():
        if file_sha256(ROOT/name) != digest:
            raise ValueError('Frozen dependency changed: ' + name)
    tests = ['tests_torch/test_grouping_repair_curve.py', 'tests_torch/test_grouping_mechanism.py']
    sources.update({name: file_sha256(ROOT/name) for name in local_sources(NEW + tests)})
    definition = {'config': config, 'source_hashes': sources, 'input_hashes': inputs,
                  'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                                  'numpy': np.__version__, 'cuda': torch.version.cuda},
                  'official_test_inference': False, 'validation_previously_explored': True}
    path = ROOT/config['output']/'protocol.json'
    if path.exists() and read(path) != definition:
        raise ValueError('Severity protocol changed; preserve the frozen study')
    if freeze and not path.exists():
        write(path, definition)
    return definition


def benchmark(config, baseline, level):
    """Synthetic, discarded full architectures; no scientific model is updated."""
    with preserved_rng():
        model = skeleton(baseline, config['blocks'], level['retained_fraction'], config['device'])
        if sum(p.numel() for p in model.parameters()) != level['expected_parameters']:
            raise AssertionError('Wrong actual compact size')
        device = torch.device(config['device'])
        tensors = {'train': torch.randint(0, 256, (128, 3, 32, 32), dtype=torch.uint8, device=device)}
        labels = {'train': torch.arange(128, device=device) % baseline['classes']}
        mean, std = torch.zeros(1, 3, 1, 1, device=device), torch.ones(1, 3, 1, 1, device=device)
        audit = discarded_update_audit(model, tensors, labels, mean, std)
        probe = deepcopy(model).train()
        optimizer = torch.optim.AdamW(probe.parameters(), lr=config['repair']['learning_rate'])
        scaler = torch.amp.GradScaler('cuda', enabled=True)
        x, y = prepare_batch(tensors['train'], mean, std), labels['train']
        timings = []
        for i in range(8):
            torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                loss = torch.nn.functional.cross_entropy(probe(x), y)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite discarded benchmark')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            if i >= 3:
                timings.append(time.perf_counter()-start)
        result = {'real_trainable_parameters': level['expected_parameters'],
                  'whole_model_saved_percent': 100*(1-level['expected_parameters']/config['expected_parent_parameters']),
                  'cuda_update_audit': audit, 'synthetic_batch_seconds': sum(timings)/len(timings),
                  'estimated_epoch_training_only_seconds': sum(timings)/len(timings)*375,
                  'hidden_widths': [b.conv1.out_channels for b in model.blocks]}
        del model, probe, optimizer, scaler, tensors, labels, x, y
        torch.cuda.empty_cache()
        return result


def prepare(config):
    out = ROOT/config['output']
    record = {'started_utc': now(), 'scientific_training': False, 'official_test_inference': False}
    try:
        tests = [NEW[-1], 'tests_torch/test_grouping_repair_curve.py', 'tests_torch/test_grouping_mechanism.py']
        checked = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', *tests],
                                 cwd=ROOT, capture_output=True, text=True)
        record['tests'] = {'returncode': checked.returncode, 'stdout': checked.stdout, 'stderr': checked.stderr}
        print(checked.stdout, flush=True)
        if checked.returncode:
            raise RuntimeError('Preflight tests failed')
        with lock('compression_curve_runner.lock'):
            torch.set_num_threads(config['cpu_threads'])
            seed_everything(config['seeds'][0])
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable')
            definition = register(config)
            baseline = read(ROOT/config['baseline_config'])
            parent = make_model(baseline)
            if sum(p.numel() for p in parent.parameters()) != config['expected_parent_parameters']:
                raise AssertionError('Wrong parent size')
            record['device'] = torch.cuda.get_device_name()
            record['benchmarks'] = {level['name']: benchmark(config, baseline, level) for level in config['levels']}
            # Replay the three existing parents without collecting new scientific features.
            tensors, labels, mean, std = load_data(baseline, torch.device(config['device']))
            record['parent_replays'] = []
            for seed in config['seeds']:
                source = make_model(baseline).to(config['device']).eval()
                source.load_state_dict(torch.load(parent_folder(seed)/'model.pt', map_location=config['device'], weights_only=True)['model'])
                actual = evaluate(source, tensors['validation'], labels['validation'], mean, std, config['repair']['batch_size'])[0]
                expected = read(parent_folder(seed)/'metrics.json')['selected_validation']
                assert_replay({'validation': expected}, {'validation': actual})
                record['parent_replays'].append({'seed': seed, 'validation': actual, 'saved_metrics_replay': True})
                del source
            del tensors, labels, mean, std, parent
            if register(config, freeze=True) != definition:
                raise ValueError('Inputs changed during preparation')
            record['estimated_training_only_seconds'] = sum(v['estimated_epoch_training_only_seconds']
                for v in record['benchmarks'].values()) * len(config['seeds']) * len(config['cases']) * config['repair']['epochs']
            record.update(status='passed', completed_utc=now(),
                          source_hashes=definition['source_hashes'], input_hashes=definition['input_hashes'])
            write(out/'readiness.json', record)
            if not (out/'state.json').exists():
                write(out/'state.json', {'status': 'ready_not_started', 'updated_utc': now()})
            report(config, 'ready_not_started')
            print('READY:18 models; training-only estimate %.2f hours' % (record['estimated_training_only_seconds']/3600), flush=True)
    except BaseException as exc:
        record.update(status='failed', exception=repr(exc), updated_utc=now())
        raise
    finally:
        path = out/'development_checks.json'
        history = read(path) if path.exists() else []
        write(path, history+[record])


def build_locals(config, baseline, source, tensors, mean, std, seed, out, state, stop):
    """One parent feature cache per site, reused by both sizes and every policy."""
    for index in config['blocks']:
        stop()
        folder = out/f'seed_{seed}'/f'block_{index}'
        expected_paths = [folder/level['name']/case/'result.json'
                          for level in config['levels'] for case in config['cases']]
        if all(p.exists() for p in expected_paths):
            for p in expected_paths:
                row = read(p)
                if file_sha256(p.parent/'block.pt') != row['checkpoint']['sha256']:
                    raise ValueError('Local block artifact changed')
            continue
        packs = {}
        for split in ('fit', 'check_calibration'):
            state(stage='collecting_parent_features', seed=seed, block=index, split=split)
            packs[split] = checked_pack(folder/(split+'.pt'), folder/(split+'.json'),
                lambda split=split: collect_source(source, index, tensors[split], mean, std,
                                                   config['collection_batch_size'], stop))
        previous_kept = None
        for level in config['levels']:
            state(stage='preparing_local_assignments', seed=seed, block=index, level=level['name'])
            assignment = assignments(packs['fit']['features'], level['retained_fraction'],
                                     seed, index, config['shuffle_seed_offset'])
            if previous_kept is not None and not set(assignment['kept_units']) <= previous_kept:
                raise AssertionError('Severity masks are not nested')
            previous_kept = set(assignment['kept_units'])
            path = folder/level['name']/'assignments.json'
            if path.exists() and read(path) != assignment:
                raise ValueError('Assignments changed')
            write(path, assignment)
            penalty = ridge_penalty(source.blocks[index], packs['fit'], assignment['kept_units'], config['ridge_alpha'])
            for case in config['cases']:
                stop()
                target = folder/level['name']/case
                if (target/'result.json').exists():
                    if file_sha256(target/'block.pt') != read(target/'result.json')['checkpoint']['sha256']:
                        raise ValueError('Local fit changed')
                    continue
                state(stage='fitting_local_consumer', seed=seed, block=index, level=level['name'], case=case)
                start = time.perf_counter()
                qs = assignment['groups'][case]
                block, fit = fit_block(source.blocks[index], packs, qs, penalty, config['device'],
                                       config['collection_batch_size'], stop)
                if case == 'original' and fit['fit']['producer_feature_mse']['fit'] > 1e-12:
                    raise AssertionError('Original producer is not exact')
                meta = save_block(block, qs, target/'block.pt')
                replica = restore_block(source.blocks[index], target/'block.pt', meta, config['device'])
                if not all(torch.equal(v, replica.state_dict()[n]) for n, v in block.state_dict().items()):
                    raise AssertionError('Local model reload failed')
                write(target/'result.json', {'seed': seed, 'block': index, 'level': level['name'],
                    'case': case, **fit, 'checkpoint': meta, 'penalty': penalty, 'seconds': time.perf_counter()-start})
                print(f"LOCAL seed{seed} block{index} {level['name']} {case}: {time.perf_counter()-start:.1f}s", flush=True)
                del block, replica
        del packs
        gc.collect()
        torch.cuda.empty_cache()


def report(config, status):
    out = ROOT/config['output']
    rows = [read(p) for p in sorted(out.glob('seed_*/models/*/*/result.json'))]
    gaps, interactions = contrasts(rows, tuple(level['name'] for level in config['levels']))
    means = []
    for case in config['cases'][1:]:
        subset = [r for r in interactions if r['case'] == case]
        if subset:
            means.append({'case': case, 'completed_pairs': len(subset),
                **{k: sum(r[k] for r in subset)/len(subset)
                   for k in ('accuracy_gap_interaction_pp', 'ce_gap_interaction')}})
    expected = len(config['levels'])*len(config['cases'])*len(config['seeds'])
    summary = {'status': status, 'completed_models': len(rows), 'expected_models': expected,
               'results': rows, 'paired_gaps': gaps, 'severity_interactions': interactions,
               'descriptive_interaction_means': means, 'official_test_inference': False, 'updated_utc': now()}
    write(out/'summary.json', summary)
    lines = ['# CIFAR fixed-site compression severity', '', 'Status: '+status, '',
             '## Hypothesis and protocol', '', config['hypothesis'], '', config['scope'], '',
             'Exact settings, selection/fit rules, endpoints and frozen hashes: `protocol.json`.', '',
             '## Measured validation results', '',
             '| Seed | Level | Assignment | Real trainables | Initial (%) | Final (%) | Final CE |',
             '|---|---|---|---:|---:|---:|---:|']
    for r in rows:
        a, b = (s['metrics']['validation'] for s in (r['snapshots'][0], r['snapshots'][-1]))
        lines.append(f"| {r['seed']} | {r['level']} | {r['case']} | {r['real_trainable_parameters']} | {100*a['accuracy']:.2f} | {100*b['accuracy']:.2f} | {b['cross_entropy']:.6f} |")
    lines += ['', '## Interpretation boundaries', '', config['primary'], '', config['secondary'], '',
              'One mixed draw per policy; three source seeds share the explored split. No novelty, significance,',
              'equivalence, global compression rule or learned-semantics conclusion is automatic.', '',
              'Prior art (canonical references.bib): '+', '.join(config['prior_art'])+'.', '']
    (out/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    return summary


def run(config):
    out = ROOT/config['output']
    with lock('compression_curve_runner.lock'):
        definition = register(config)
        ready = read(out/'readiness.json')
        if ready['status'] != 'passed' or any(ready[k] != definition[k] for k in ('source_hashes', 'input_hashes')):
            raise ValueError('Readiness does not cover frozen inputs')
        def stop():
            if (out/'STOP').exists():
                raise Paused()
        def state(**fields):
            write(out/'state.json', {'status': 'running', 'pid': os.getpid(), **fields, 'updated_utc': now()})
        try:
            seed_everything(config['seeds'][0])
            baseline = read(ROOT/config['baseline_config'])
            state(stage='loading_data')
            tensors, labels, mean, std = load_data(baseline, torch.device(config['device']))
            for seed in config['seeds']:
                stop()
                seed_everything(seed)
                source = make_model(baseline).to(config['device']).eval()
                source.load_state_dict(torch.load(parent_folder(seed)/'model.pt', map_location=config['device'], weights_only=True)['model'])
                build_locals(config, baseline, source, tensors, mean, std, seed, out, state, stop)
                for level in config['levels']:
                    for case in config['cases']:
                        stop()
                        seed_everything(seed)
                        folder = out/f'seed_{seed}'/'models'/level['name']/case
                        def reload_model(path):
                            return load_compact(path, baseline, config['blocks'], level['retained_fraction'], config['device'])
                        if (folder/'native.json').exists():
                            if file_sha256(folder/'native.pt') != read(folder/'native.json')['sha256']:
                                raise ValueError('Native compact state changed')
                            model = reload_model(folder/'native.pt')
                        else:
                            model = deepcopy(source).eval()
                            for index in config['blocks']:
                                local = out/f'seed_{seed}'/f'block_{index}'/level['name']/case
                                meta = read(local/'result.json')['checkpoint']
                                model.blocks[index] = restore_block(source.blocks[index], local/'block.pt', meta, config['device'])
                            digest = save_model(model, folder/'native.pt')
                            write(folder/'native.json', {'sha256': digest, 'seed': seed,
                                  'level': level['name'], 'case': case, 'test_inference': False})
                        if sum(p.numel() for p in model.parameters()) != level['expected_parameters']:
                            raise AssertionError('Whole-model compact count mismatch')
                        def progress(row, counts):
                            state(stage='repair', seed=seed, level=level['name'], case=case, epoch=row['epoch'],
                                  total_epochs=config['repair']['epochs'], validation=row['validation'],
                                  epoch_seconds=row['epoch_seconds'], optimizer_counts=counts)
                            print(f"REPAIR seed{seed} {level['name']} {case}: {row['epoch']}/30 val={100*row['validation']['accuracy']:.2f}% ({row['epoch_seconds']:.1f}s)", flush=True)
                        state(stage='initial_snapshot', seed=seed, level=level['name'], case=case)
                        row = trajectory(model, reload_model, tensors, labels, mean, std, config['repair'], seed,
                                         folder, config['snapshots'], out/'STOP', progress)
                        if row is None:
                            raise Paused()
                        row.update(dataset='cifar10', level=level['name'], case=case,
                                   whole_model_saved_percent=100*(1-level['expected_parameters']/config['expected_parent_parameters']))
                        write(folder/'result.json', row)
                        report(config, 'running')
                        del model
                        gc.collect()
                        torch.cuda.empty_cache()
                del source
            summary = report(config, 'completed')
            if summary['completed_models'] != summary['expected_models']:
                raise AssertionError('Missing completed trajectories')
            definition = register(config)
            checked = 0
            for p in out.glob('seed_*/models/*/*/epoch_*/result.json'):
                checked_snapshot(p.parent)
                checked += 2
            write(out/'completion_audit.json', {'status': 'passed', 'completed_models': summary['completed_models'],
                'snapshot_artifact_hashes_checked': checked, 'expected_snapshot_artifacts': summary['expected_models']*len(config['snapshots'])*2,
                'registered_source_input_hashes_checked': len(set(definition['source_hashes']) | set(definition['input_hashes'])),
                'updated_utc': now()})
            write(out/'state.json', {'status': 'completed', 'completed_models': summary['completed_models'], 'updated_utc': now()})
        except BaseException as exc:
            status = 'paused' if isinstance(exc, Paused) else 'failed'
            report(config, status)
            state_record = {'status': status, 'exception': repr(exc), 'updated_utc': now()}
            write(out/'state.json', state_record)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args()
    config = read(ROOT/CONFIG)
    torch.set_num_threads(config['cpu_threads'])
    prepare(config) if args.prepare else run(config)
