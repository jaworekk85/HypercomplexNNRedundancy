"""Audit completed extension artifacts and summarize paired validation endpoints.

No model checkpoint is loaded and no model inference or dataset download occurs.
Only saved validation logits/labels are loaded on CPU to independently check metrics.
"""
import json
from pathlib import Path
import statistics as st
import zipfile

import numpy as np
import torch

from src.data.cifar_cached import file_sha256

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/repair_replication'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    import csv
    protocol = read(OUT/'protocol.json')
    completed = read(OUT/'completion_audit.json')
    assert completed['status'] == 'passed' and completed['records'] == 36
    assert read(OUT/'state.json')['status'] == 'completed'
    checked = 0
    for field in ('source_hashes', 'input_hashes'):
        for name, digest in protocol[field].items():
            assert file_sha256(ROOT/name) == digest, name
            checked += 1
    assert file_sha256(OUT/'protocol.json') == completed['protocol_sha256']
    assert file_sha256(OUT/'metadata.zip') == completed['metadata_sha256']
    for name, digest in completed['tables_sha256'].items():
        assert file_sha256(OUT/name) == digest, name
    for name, hashes in completed['artifacts'].items():
        assert file_sha256(ROOT/name/'model.pt') == hashes['model']
        assert file_sha256(ROOT/name/'validation_logits.pt') == hashes['logits']
    with zipfile.ZipFile(OUT/'metadata.zip') as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            assert archive.read(name) == (OUT/name).read_bytes(), name
        metadata_records = len(archive.namelist())
    rows = list(csv.DictReader((OUT/'endpoints.csv').open(encoding='utf-8')))
    assert len(rows) == 84 and sum(r['reused_baseline'] == 'False' for r in rows) == 36
    keys = [(r['family'], r['dataset'], r['seed'], r['method'], r['budget']) for r in rows]
    assert len(set(keys)) == len(keys)
    max_ce_error = 0.
    for r in rows:
        path = ROOT/r['artifact_path']
        assert file_sha256(path/'model.pt') == r['checkpoint_sha256']
        assert file_sha256(path/'validation_logits.pt') == r['logits_sha256']
        saved = torch.load(path/'validation_logits.pt', map_location='cpu', weights_only=True)
        logits = saved['logits'].double().numpy()
        labels = saved['labels'].numpy()
        assert logits.shape == (1000, 10) and labels.shape == (1000,)
        assert np.isfinite(logits).all()
        accuracy = float((logits.argmax(1) == labels).mean())
        shifted = logits-logits.max(1, keepdims=True)
        ce = float((np.log(np.exp(shifted).sum(1))-shifted[np.arange(len(labels)), labels]).mean())
        assert abs(accuracy-float(r['accuracy'])) < 1e-12
        error = abs(ce-float(r['ce']))
        assert error < 1e-5, (r['artifact_path'], error)
        max_ce_error = max(max_ce_error, error)
        expected = 137290 if r['family'] == 'QResNet20' else 19098
        assert int(r['real_parameters']) == expected
    means = list(csv.DictReader((OUT/'means.csv').open(encoding='utf-8')))
    for r in means:
        part = [v for v in rows if all(v[k] == r[k] for k in ('family', 'dataset', 'method', 'budget'))]
        assert len(part) == 3 and {v['seed'] for v in part} == {'2026', '2027', '2028'}
        for metric in ('accuracy', 'ce', 'CHECK_mse', 'real_parameters'):
            values = [float(v[metric]) for v in part]
            assert abs(st.mean(values)-float(r[metric])) < 1e-10
            assert abs(st.stdev(values)-float(r[metric+'_sd'])) < 1e-10
    pairs = list(csv.DictReader((OUT/'paired.csv').open(encoding='utf-8')))
    for r in pairs:
        values = {v['method']: float(v['accuracy']) for v in rows if all(v[k] == r[k] for k in ('family', 'dataset', 'seed', 'budget'))}
        assert abs(100*(values[r['left']]-values[r['right']])-float(r['difference_pp'])) < 1e-10
    lines = ['# Exploratory architecture and A6 replication', '',
        '**Complete December 3, 2026 at 00:40 Europe/Warsaw.** All 18 native and 18 repaired new conditions completed; numerical and independent reporting audits passed.', '',
        '## Hypotheses', '', '[Registered definitions](PROTOCOL.md). Does direct compensation finish below same-mask removal after equal repair on Q-ResNet-20? Does A6 retain useful recovery at both endpoints? These are exploratory questions, without GO gates or confirmatory tests.', '',
        '## Measured results', '', 'Validation accuracy (%), three-parent mean +/- sample SD. Final 30 epochs, normal BN. Real baseline endpoints are reused, not additional independent replications.', '',
        '| Architecture | Dataset | Method | Real parameters | 0 epochs | 30 epochs |', '|---|---|---|---:|---:|---:|']
    for family, ds in [('QResNet20', 'cifar'), ('real_CNN6', 'cifar'), ('real_CNN6', 'eurosat')]:
        methods = ['C_none', 'GRAIL+proj', 'C_direct', 'A6'] if family == 'QResNet20' else ['C_none', 'official_GRAIL', 'sequential_GRAIL', 'C_direct', 'A6']
        for method in methods:
            values = {int(r['budget']): r for r in means if (r['family'], r['dataset'], r['method']) == (family, ds, method)}
            fmt = lambda b: f"{100*float(values[b]['accuracy']):.2f} +/- {100*float(values[b]['accuracy_sd']):.2f}"
            lines.append(f"| {family} | {ds} | {method} | {round(float(values[0]['real_parameters']))} | {fmt(0)} | {fmt(30)} |")
    lines += ['', 'Paired accuracy differences in percentage points; positive-seed counts count the same three parent seeds, not independent domain replications.', '',
              '| Architecture | Dataset | Contrast | 0 epochs | Positive seeds | 30 epochs | Positive seeds |', '|---|---|---|---:|---:|---:|---:|']
    summary = []
    for family, ds in [('QResNet20', 'cifar'), ('real_CNN6', 'cifar'), ('real_CNN6', 'eurosat')]:
        grail = 'GRAIL+proj' if family == 'QResNet20' else 'official_GRAIL'
        for left, right in [('C_direct', 'C_none'), ('C_direct', grail), ('A6', 'C_none')]:
            values = {b: [float(r['difference_pp']) for r in pairs if (r['family'], r['dataset'], r['left'], r['right'], int(r['budget'])) == (family, ds, left, right, b)] for b in (0, 30)}
            assert all(len(v) == 3 for v in values.values())
            summary.append({'family': family, 'dataset': ds, 'left': left, 'right': right,
                            'mean_difference_0_pp': st.mean(values[0]), 'mean_difference_30_pp': st.mean(values[30]),
                            'positive_seeds_0': sum(v > 0 for v in values[0]), 'positive_seeds_30': sum(v > 0 for v in values[30])})
            lines.append(f"| {family} | {ds} | {left} - {right} | {st.mean(values[0]):+.2f} | {sum(v>0 for v in values[0])}/3 | {st.mean(values[30]):+.2f} | {sum(v>0 for v in values[30])}/3 |")
    lines += ['', '[All accuracy/CE/CHECK endpoints](endpoints.csv), [means/SD](means.csv), [per-parent contrasts](paired.csv), [numerical audit](completion_audit.json), [reporting audit](reporting_audit.json), [metadata archive](metadata.zip).', '',
        '## Interpretation', '',
        '- Q-ResNet reproduces the mean ranking reversal on a residual architecture: direct is strongest before repair but finishes 1.20 pp below removal and 1.73 pp below projected GRAIL. The below-removal result occurs in 2/3 seeds; the remaining seed favors direct by 0.30 pp. Direct finishes below GRAIL in all 3 seeds. This supports an architectural extension of the exploratory observation, not a universal ordering.',
        '- Q-ResNet A6 finishes 0.67 pp above removal on average (2/3 positive seeds; the other is -0.20 pp), retaining a large immediate advantage. It is not a formal non-inferiority result.',
        '- Real A6 improves repaired accuracy relative to full direct on both datasets. It finishes 0.73 pp below removal on CIFAR and 0.30 pp above removal on EuroSAT. Thus it mitigates the direct-fit deficit, rather than establishing a uniformly superior pruning recipe.',
        '- Q-ResNet parent/compact trainables are 271,594/137,290 (49.45% actual savings). Half internal-unit removal differs from CNN6 all-convolution removal; residual outputs/shortcuts and classifier width are unchanged. Direct fits the unchanged-width classifier to propagated features; A6 restores its inherited weights. Real CNN6 remains exactly 19,098 compact parameters.', '',
        '## Limits and next decision', '',
        'All results are explored validation on three existing, historically validation-selected ResNet parents; normal BN and one fixed final repair recipe. No new parent training or test access occurred. The same parents underpin several contrasts. Readout ablation is not proof of the proposed conditioning/BN mechanism. Generic ranking reversal and sequential compensation have prior art (LITERATURE.md).', '',
        'The evidence warrants PROPOSING Q-ResNet as a confirmatory architecture arm, subject to user approval and an exact new-parent/data/selection recipe. Do not silently add it to the DRAFT or freeze/run it. H2 would additionally need the matched B1 pair, absent from this four-method exploratory grid. The current H1/H2/H3 definitions and protected-data prohibition remain unchanged. No further mechanism diagnostics or extra experiments are queued.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    report = {'status': 'passed', 'checked_frozen_sources_inputs': checked, 'validation_logits_recomputed': len(rows),
        'new_endpoint_records': 36, 'reused_baseline_records': 48, 'new_native': 18, 'new_repaired': 18,
        'metadata_records_verified': metadata_records, 'mean_rows_checked': len(means), 'paired_rows_checked': len(pairs),
        'maximum_CE_recompute_error': max_ce_error, 'paired_summary': summary,
        'table_hashes': completed['tables_sha256'], 'completion_audit_sha256': file_sha256(OUT/'completion_audit.json'),
        'report_sha256': file_sha256(OUT/'REPORT.md'), 'reporting_source_sha256': file_sha256(Path(__file__)),
        'model_forward_passes': 0, 'model_checkpoints_loaded': 0, 'protected_dataset_access': False}
    (OUT/'reporting_audit.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'paired_summary'}, indent=2))


if __name__ == '__main__':
    main()
