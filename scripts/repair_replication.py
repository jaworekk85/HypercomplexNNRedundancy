"""One resumable GPU queue: Q-ResNet-20 first, then six real CNN6 A6 repairs."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import platform
import statistics
import time
import zipfile

import numpy as np
import torch

from scripts.cifar_grouping_severity import local_sources
from scripts.compensation_diagnostics import ROOT, read, write, now, table, awake
from scripts.go_no_go_e0 import cache_data
from scripts.real_valued_control import parent_real
from scripts.run_activation_queue import lock
from src.attribution_ablation import without_readout_compensation
from src.cnn_training import evaluate, first_update_audit, prepare_batch, seed_everything
from src.compression.component_reassembly import project_hamilton_kernel
from src.data.cifar_cached import file_sha256
from src.go_no_go_compensation import plain, parent_bank, reconstruction
from src.go_no_go_data import test_guard
from src.go_no_go_resilient_io import sharing_retry
from src.go_no_go_training import repair
from src.models.cifar_resnet import CifarResNet20
from src.models.quaternion_conv_torch import hamilton_kernel
from src.resnet20_repair_replication import (masks_for_parent, compact_model,
    teacher_bank, projected_grail, direct_fit, check_errors)
from src.trainable_map_repair import atomic_save

CONFIG = 'configs/repair_replication.json'
NEW = [CONFIG, 'scripts/repair_replication.py', 'src/resnet20_repair_replication.py',
       'tests_torch/test_resnet20_repair_replication.py', 'results/repair_replication/PROTOCOL.md']


def parent_folder(seed):
    return ROOT / ('results/resnet20_baselines' if seed == 2026 else f'results/resnet20_replication_baselines/seed_{seed}')


def make_resnet(config, seed, device, masks=None):
    base = read(ROOT/config['resnet_base_config'])
    hidden = [len(k) for k in masks] if masks is not None else None
    model = CifarResNet20('quaternion', base['real_widths'], base['quaternion_widths'], base['classes'], hidden).to(device)
    if masks is None:
        path = parent_folder(seed)/'quaternion/model.pt'
        if file_sha256(path) != read(parent_folder(seed)/'quaternion/metrics.json')['checkpoint_sha256']:
            raise AssertionError('ResNet parent checkpoint changed')
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True)['model'])
    return model.eval()


def real_base(ds, seed, method, budget):
    folder = ROOT/'results/real_valued_control/runs'/ds/str(seed)/'19098'/method
    return folder/('native' if budget == 0 else 'normal_BN/30')


def pin(config, freeze=False):
    sources, inputs, lineage = {}, {}, []
    previous = [ROOT/'results/real_valued_control/protocol.json']
    previous += [parent_folder(s)/'protocol.json' for s in config['seeds']]
    checks = 0
    for path in previous:
        old = read(path)
        for field in ('source_hashes', 'input_hashes'):
            for name, digest in old[field].items():
                if file_sha256(ROOT/name) != digest:
                    raise AssertionError('Frozen predecessor drift: '+name)
                (sources if field == 'source_hashes' else inputs)[name] = digest
                checks += 1
        lineage.append({'path': path.relative_to(ROOT).as_posix(), 'sha256': file_sha256(path)})
    for name in local_sources(NEW):
        sources[name] = file_sha256(ROOT/name)
    official = '.cache/third_party/grail/grail-vision/compensation/prune_compensation.py'
    sources[official] = file_sha256(ROOT/official)
    for seed in config['seeds']:
        for name in ('quaternion/model.pt', 'quaternion/metrics.json', 'summary.json'):
            path = parent_folder(seed)/name
            inputs[path.relative_to(ROOT).as_posix()] = file_sha256(path)
    for ds in config['real_A6_datasets']:
        for seed in config['seeds']:
            for method in ('C_none', 'official_GRAIL', 'sequential_GRAIL', 'sequential_dense_direct'):
                for budget in (0, 30):
                    folder = real_base(ds, seed, method, budget)
                    meta = read(folder/'result.json')
                    for filename, field in (('model.pt', 'checkpoint_sha256'), ('validation_logits.pt', 'logits_sha256')):
                        if file_sha256(folder/filename) != meta[field]:
                            raise AssertionError('Real baseline artifact drift')
                    for filename in ('result.json', 'model.pt', 'validation_logits.pt'):
                        path = folder/filename
                        inputs[path.relative_to(ROOT).as_posix()] = file_sha256(path)
    for ds in ('cifar', 'eurosat'):
        for suffix in ('.pt', '.json'):
            name = '.cache/go_no_go/data/'+ds+suffix
            inputs[name] = file_sha256(ROOT/name)
    base = read(ROOT/config['resnet_base_config'])
    with np.load(ROOT/base['split_source']) as a, np.load(ROOT/'results/cifar_cnn/split_indices.npz') as b:
        assert all(np.array_equal(a[k], b[k]) for k in ('train', 'validation', 'calibration'))
    definition = {'config': config, 'source_hashes': sources, 'input_hashes': inputs,
        'lineage': lineage, 'predecessor_checks': checks,
        'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                        'numpy': np.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()},
        'split_agreement': True, 'test_access': False, 'confirmatory_runs_authorized': False}
    path = ROOT/config['output']/'protocol.json'
    if path.exists() and read(path) != definition:
        raise AssertionError('Frozen extension definition drift')
    if freeze and not path.exists():
        write(path, definition)
    return definition


def prepare(config):
    out = ROOT/config['output']
    with lock('compression_curve_runner.lock'), test_guard(), sharing_retry(out):
        definition = pin(config)
        assert torch.cuda.is_available()
        seed_everything(2026)
        audits = []
        for seed in config['seeds']:
            parent = make_resnet(config, seed, config['device'])
            compact = compact_model(parent, masks_for_parent(parent, config['fraction']))
            for name, model in (('parent', parent), ('compact', compact)):
                probe = deepcopy(model)
                x = torch.randn(16, 3, 32, 32, device=config['device'])
                y = torch.arange(16, device=config['device']) % 10
                audit = first_update_audit(probe, x, y, torch.optim.SGD(probe.parameters(), lr=.001))
                assert len(audit['quaternion_layers']) == 19
                audits.append({'seed': seed, 'model': name, 'real_parameters': sum(p.numel() for p in model.parameters()), **audit})
                del probe, x, y
            for block in parent.blocks:
                kernel = block.conv2.kernel.detach().double()
                assert float((project_hamilton_kernel(hamilton_kernel(kernel))-kernel).abs().max()) <= 1e-12
            del parent, compact
            gc.collect(); torch.cuda.empty_cache()
        # Test result is supplied by the CLI launch only after pytest passes.
        test = read(ROOT/'.cache/repair_replication_tests.json')
        assert test['status'] == 'passed' and test['source_hashes'] == {n: file_sha256(ROOT/n) for n in NEW if n.endswith('.py')}
        definition = pin(config, True)
        write(out/'readiness.json', {'status': 'passed', 'created_utc': now(), 'audits': audits,
            'synthetic_tests': test, 'source_hashes': definition['source_hashes'], 'scientific_results_started': False})
        write(out/'state.json', {'status': 'ready', 'updated_utc': now()})
        print('READY: six GPU parent/compact audits; all 19 Hamilton layers have gradients/updates. No results yet.', flush=True)


class Worker:
    def __init__(self, config):
        self.config, self.out = config, ROOT/config['output']

    def state(self, **fields):
        if (self.out/'STOP').exists():
            raise InterruptedError('Extension STOP requested')
        write(self.out/'state.json', {'status': 'running', 'pid': os.getpid(), 'updated_utc': now(), **fields})

    def score(self, model, bank, tensors, labels, mean, std, path, fields, parent=None, masks=None):
        metrics, logits = evaluate(model, tensors['validation'], labels['validation'], mean, std, self.config['validation_batch_size'])
        errors = (check_errors(model, bank, tensors, mean, std, self.config['fit_batch_size']) if fields['family'] == 'QResNet20'
                  else reconstruction(model, parent, masks, bank, tensors, mean, std, 100))
        atomic_save({'model': {k: v.detach().cpu() for k, v in model.state_dict().items()}}, path/'model.pt')
        atomic_save({'logits': torch.from_numpy(logits), 'labels': labels['validation'].cpu()}, path/'validation_logits.pt')
        reloaded = deepcopy(model)
        reloaded.load_state_dict(torch.load(path/'model.pt', map_location=self.config['device'], weights_only=True)['model'])
        _, replay = evaluate(reloaded, tensors['validation'], labels['validation'], mean, std, self.config['validation_batch_size'])
        if not np.array_equal(logits, replay):
            raise AssertionError('Serialization changed validation logits')
        row = {**fields, 'accuracy': metrics['accuracy'], 'ce': metrics['cross_entropy'], 'CHECK_mse': errors['pooled_mse'],
            'CHECK_per_consumer': errors, 'real_parameters': sum(p.numel() for p in model.parameters()),
            'checkpoint_sha256': file_sha256(path/'model.pt'), 'logits_sha256': file_sha256(path/'validation_logits.pt'),
            'artifact_path': path.relative_to(ROOT).as_posix(), 'reload_exact': True, 'test_access': False,
            'BN_recipe': 'normal_BN', 'reused_baseline': False}
        write(path/'result.json', row)
        print(f"ENDPOINT {row['family']} {row['dataset']} seed{row['seed']} {row['method']} epoch{row['budget']}: {100*row['accuracy']:.2f}% CE={row['ce']:.4f}", flush=True)
        self.export()
        return row

    def folder(self, family, ds, seed, method, budget):
        return self.out/'runs'/family/ds/str(seed)/method/str(budget)

    def completed(self, path):
        if not (path/'result.json').exists():
            return False
        row = read(path/'result.json')
        for filename, field in (('model.pt', 'checkpoint_sha256'), ('validation_logits.pt', 'logits_sha256')):
            if file_sha256(path/filename) != row[field]:
                raise AssertionError('Completed extension artifact changed')
        return True

    def native_resnet(self, seed, tensors, labels, mean, std):
        if all(self.completed(self.folder('QResNet20', 'cifar', seed, m, 0)) for m in self.config['resnet_methods']):
            return
        self.state(stage='native_parent_bank', family='QResNet20', dataset='cifar', seed=seed)
        seed_everything(seed)
        parent = make_resnet(self.config, seed, self.config['device'])
        masks = masks_for_parent(parent, self.config['fraction'])
        metrics, _ = evaluate(parent, tensors['validation'], labels['validation'], mean, std, 128)
        expected = read(parent_folder(seed)/'quaternion/metrics.json')['selected_validation']
        if metrics['accuracy'] != expected['accuracy'] or abs(metrics['cross_entropy']-expected['cross_entropy']) > 1e-5:
            raise AssertionError('ResNet selected-parent replay mismatch')
        write(self.out/'runs/QResNet20/cifar'/str(seed)/'parent.json',
              {'seed': seed, 'dataset': 'cifar', **metrics, 'selection': read(parent_folder(seed)/'quaternion/metrics.json')['selected_epoch'],
               'real_parameters': sum(p.numel() for p in parent.parameters()), 'test_access': False})
        bank = teacher_bank(parent, tensors, mean, std, self.config['fit_batch_size'])
        none = compact_model(parent, masks)
        fields = {'family': 'QResNet20', 'dataset': 'cifar', 'seed': seed, 'fraction': .5, 'budget': 0,
            'masks': masks, 'parent_parameters': sum(p.numel() for p in parent.parameters()),
            'hidden_widths': [len(k) for k in masks]}
        self.score(none, bank, tensors, labels, mean, std, self.folder('QResNet20', 'cifar', seed, 'C_none', 0), {**fields, 'method': 'C_none'})
        self.state(stage='native_GRAIL', family='QResNet20', dataset='cifar', seed=seed)
        grail, audit = projected_grail(parent, masks, bank, self.config['alpha'])
        self.score(grail, bank, tensors, labels, mean, std, self.folder('QResNet20', 'cifar', seed, 'GRAIL+proj', 0), {**fields, 'method': 'GRAIL+proj', 'fit_audit': audit})
        def progress(i):
            self.state(stage='native_direct_fit', family='QResNet20', dataset='cifar', seed=seed, consumer=i)
            print(f'FIT QResNet20 seed{seed} consumer {i+1}/10', flush=True)
        direct, fits = direct_fit(grail, bank, tensors, mean, std, self.config['alpha'], self.config['fit_batch_size'], progress)
        self.score(direct, bank, tensors, labels, mean, std, self.folder('QResNet20', 'cifar', seed, 'C_direct', 0), {**fields, 'method': 'C_direct', 'fit_audit': fits})
        ablated = without_readout_compensation(direct, none)
        self.score(ablated, bank, tensors, labels, mean, std, self.folder('QResNet20', 'cifar', seed, 'A6', 0), {**fields, 'method': 'A6', 'readout_only_restored': True})

    def repair_one(self, family, ds, seed, method, model, bank, tensors, labels, mean, std, parent=None, masks=None):
        path = self.folder(family, ds, seed, method, 30)
        if self.completed(path):
            return
        native = self.folder(family, ds, seed, method, 0)
        if not self.completed(native):
            raise AssertionError('Native endpoint must be completed before repair')
        meta = read(native/'result.json')
        model.load_state_dict(torch.load(native/'model.pt', map_location=self.config['device'], weights_only=True)['model'])
        def progress(row, counts):
            self.state(stage='repair', family=family, dataset=ds, seed=seed, method=method, epoch=row['epoch'],
                       epoch_seconds=row['epoch_seconds'])
            print(f"REPAIR {family} {ds} seed{seed} {method}: {row['epoch']}/30, {row['epoch_seconds']:.1f}s, val {100*row['validation']['accuracy']:.2f}%", flush=True)
            self.export()
        self.state(stage='repair', family=family, dataset=ds, seed=seed, method=method, epoch=0)
        model, history, counts, done = repair(model, tensors, labels, mean, std, self.config['repair'], seed, path/'last.pt', self.out/'STOP', progress)
        if not done:
            raise InterruptedError('Repair paused; last completed epoch retained')
        fields = {k: meta[k] for k in ('family', 'dataset', 'seed', 'method', 'fraction')}
        self.score(model, bank, tensors, labels, mean, std, path, {**fields, 'budget': 30, 'history': history, 'optimizer_counts': counts}, parent, masks)

    def resnet_phase(self, native_only):
        tensors, labels, mean, std = cache_data('cifar', self.config['device'])
        for seed in self.config['seeds']:
            if native_only:
                self.native_resnet(seed, tensors, labels, mean, std)
            else:
                self.state(stage='load_repair_bank', family='QResNet20', dataset='cifar', seed=seed)
                parent = make_resnet(self.config, seed, self.config['device'])
                masks = masks_for_parent(parent, self.config['fraction'])
                bank = teacher_bank(parent, tensors, mean, std, self.config['fit_batch_size'], ('check_calibration',))
                for method in self.config['resnet_methods']:
                    model = make_resnet(self.config, seed, self.config['device'], masks)
                    self.repair_one('QResNet20', 'cifar', seed, method, model, bank, tensors, labels, mean, std)
                    del model
                del parent, bank
            gc.collect(); torch.cuda.empty_cache()

    def real_phase(self):
        for ds in self.config['real_A6_datasets']:
            tensors, labels, mean, std = cache_data(ds, self.config['device'])
            for seed in self.config['seeds']:
                self.state(stage='real_A6', family='real_CNN6', dataset=ds, seed=seed)
                parent = parent_real(ds, seed, self.config['device'])
                direct_path = real_base(ds, seed, 'sequential_dense_direct', 0)
                none_path = real_base(ds, seed, 'C_none', 0)
                masks = read(direct_path/'result.json')['masks']
                none = plain(parent, masks)
                none.load_state_dict(torch.load(none_path/'model.pt', map_location=self.config['device'], weights_only=True)['model'])
                direct = plain(parent, masks)
                direct.load_state_dict(torch.load(direct_path/'model.pt', map_location=self.config['device'], weights_only=True)['model'])
                ablated = without_readout_compensation(direct, none)
                assert sum(p.numel() for p in ablated.parameters()) == 19098
                bank = parent_bank(parent, tensors, mean, std, 100, ('check_calibration',))
                native = self.folder('real_CNN6', ds, seed, 'A6', 0)
                if not self.completed(native):
                    probe = deepcopy(ablated)
                    audit = first_update_audit(probe, prepare_batch(tensors['train'][:16], mean, std), labels['train'][:16], torch.optim.SGD(probe.parameters(), lr=.001))
                    del probe
                    self.score(ablated, bank, tensors, labels, mean, std, native,
                        {'family': 'real_CNN6', 'dataset': ds, 'seed': seed, 'method': 'A6', 'budget': 0, 'fraction': .5,
                         'masks': masks, 'readout_only_restored': True, 'update_audit': audit,
                         'direct_native_sha256': file_sha256(direct_path/'model.pt'), 'none_native_sha256': file_sha256(none_path/'model.pt')}, parent, masks)
                self.repair_one('real_CNN6', ds, seed, 'A6', ablated, bank, tensors, labels, mean, std, parent, masks)
                del parent, direct, none, ablated, bank
                gc.collect(); torch.cuda.empty_cache()
            del tensors, labels, mean, std
            gc.collect(); torch.cuda.empty_cache()

    def records(self):
        records = [read(p) for p in sorted((self.out/'runs').glob('*/*/*/*/*/result.json'))]
        for ds in self.config['real_A6_datasets']:
            for seed in self.config['seeds']:
                for method in ('C_none', 'official_GRAIL', 'sequential_GRAIL', 'sequential_dense_direct'):
                    for budget in (0, 30):
                        old = read(real_base(ds, seed, method, budget)/'result.json')
                        records.append({**old, 'family': 'real_CNN6', 'dataset': ds, 'seed': seed, 'budget': budget,
                                        'method': 'C_direct' if method == 'sequential_dense_direct' else method,
                                        'fraction': .5, 'BN_recipe': 'normal_BN', 'reused_baseline': True})
        return records

    def export(self):
        records = self.records()
        scalar = lambda row: {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
        table(self.out/'endpoints.csv', [scalar(r) for r in records])
        groups = sorted({(r['family'], r['dataset'], r['method'], r['budget']) for r in records})
        means = []
        for family, ds, method, budget in groups:
            part = [r for r in records if (r['family'], r['dataset'], r['method'], r['budget']) == (family, ds, method, budget)]
            if len(part) != 3:
                continue
            mean = {'family': family, 'dataset': ds, 'method': method, 'budget': budget, 'n_parents': 3}
            for field in ('accuracy', 'ce', 'CHECK_mse', 'real_parameters'):
                mean[field] = statistics.fmean(r[field] for r in part)
                mean[field+'_sd'] = statistics.stdev(r[field] for r in part)
            means.append(mean)
        table(self.out/'means.csv', means)
        pairs = []
        for family, ds in sorted({(r['family'], r['dataset']) for r in records}):
            for seed in self.config['seeds']:
                for budget in (0, 30):
                    part = {r['method']: r for r in records if (r['family'], r['dataset'], r['seed'], r['budget']) == (family, ds, seed, budget)}
                    grail = 'GRAIL+proj' if family == 'QResNet20' else 'official_GRAIL'
                    for left, right in [('C_direct', 'C_none'), ('C_direct', grail), ('A6', 'C_none')]:
                        if left in part and right in part:
                            pairs.append({'family': family, 'dataset': ds, 'seed': seed, 'budget': budget, 'left': left, 'right': right,
                                          'difference_pp': 100*(part[left]['accuracy']-part[right]['accuracy'])})
        table(self.out/'paired.csv', pairs)
        fresh = [r for r in records if not r['reused_baseline']]
        lines = ['# Exploratory architecture and A6 replication', '', '## Hypotheses', '',
                 '[Registered definitions](PROTOCOL.md). Q-ResNet reversal and A6 endpoints are questions; no GO gates or confirmatory inference.', '',
                 '## Measurements', '', f"Completed new native endpoints: {sum(r['budget']==0 for r in fresh)}/18; repairs: {sum(r['budget']==30 for r in fresh)}/18.", '',
                 'Normal BN, final 30 epochs, three-parent mean accuracy (%) with sample SD. Missing cells are pending, not negative results.', '',
                 '| Family | Dataset | Method | Real parameters | 0 epochs | 30 epochs |', '|---|---|---|---:|---:|---:|']
        for family, ds, method in sorted({(r['family'], r['dataset'], r['method']) for r in records}):
            cells = {r['budget']: r for r in means if (r['family'], r['dataset'], r['method']) == (family, ds, method)}
            fmt = lambda b: f"{100*cells[b]['accuracy']:.2f} +/- {100*cells[b]['accuracy_sd']:.2f}" if b in cells else 'pending'
            params = str(round(next(iter(cells.values()))['real_parameters'])) if cells else 'pending'
            lines.append(f'| {family} | {ds} | {method} | {params} | {fmt(0)} | {fmt(30)} |')
        lines += ['', '[Per-parent endpoints with CE/CHECK MSE](endpoints.csv), [means/SD](means.csv), [paired differences](paired.csv).', '',
                  '## Interpretation and limits', '', 'No aggregate conclusion until the specified grid is complete. All values are exploratory validation; real controls reuse audited endpoints and are not new independent parents. Q-ResNet narrows only internal residual-block widths, unlike all-convolution CNN6 pruning; compare actual parameters. No test access, confirmatory freeze or new parent training. Generic ranking reversal and sequential compensation have prior art; see LITERATURE.md.']
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')

    def finalize(self):
        records = [read(p) for p in sorted((self.out/'runs').glob('*/*/*/*/*/result.json'))]
        if len(records) != 36:
            raise AssertionError('Incomplete 18 native / 18 repaired grid')
        checked = {}
        for row in records:
            path = ROOT/row['artifact_path']
            if not self.completed(path):
                raise AssertionError('Missing endpoint')
            checked[path.relative_to(ROOT).as_posix()] = {'model': row['checkpoint_sha256'], 'logits': row['logits_sha256']}
        self.export()
        archive = self.out/'metadata.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted((self.out/'runs').rglob('*.json')):
                z.write(path, path.relative_to(self.out).as_posix())
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise AssertionError('Metadata ZIP failed CRC')
        write(self.out/'completion_audit.json', {'status': 'passed', 'updated_utc': now(), 'records': 36,
            'artifacts': checked, 'tables_sha256': {n: file_sha256(self.out/n) for n in ('endpoints.csv', 'means.csv', 'paired.csv')},
            'metadata_sha256': file_sha256(archive), 'protocol_sha256': file_sha256(self.out/'protocol.json'),
            'test_access': False, 'confirmatory_runs_authorized': False})


def run(config):
    out = ROOT/config['output']
    with lock('compression_curve_runner.lock'), test_guard(), awake(), sharing_retry(out):
        definition = pin(config)
        if read(out/'readiness.json')['source_hashes'] != definition['source_hashes']:
            raise AssertionError('Readiness source mismatch')
        worker = Worker(config)
        try:
            worker.resnet_phase(True)
            worker.resnet_phase(False)
            worker.real_phase()
            worker.state(stage='final_audit')
            pin(config)
            worker.finalize()
            write(out/'state.json', {'status': 'completed', 'updated_utc': now(), 'test_access': False})
            print('COMPLETE: 18 native / 18 repaired conditions, audits passed.', flush=True)
        except BaseException as exc:
            worker.export()
            write(out/'state.json', {'status': 'paused' if isinstance(exc, InterruptedError) else 'failed',
                  'exception': repr(exc), 'updated_utc': now(), 'test_access': False})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    config = read(ROOT/CONFIG)
    torch.set_num_threads(config['cpu_threads'])
    if args.prepare:
        prepare(config)
    elif args.run:
        run(config)
    else:
        parser.error('Choose --prepare or --run')


if __name__ == '__main__':
    main()
