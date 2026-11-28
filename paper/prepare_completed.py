"""Integrate the completed repair, selection and exact compact scratch studies.

Runs the historical evidence checks first, then replaces the printed endpoint
table. Numerical sources/configurations and canonical bibliography are read-only.
"""
import json
from pathlib import Path

import prepare

HERE, ROOT = prepare.HERE, prepare.ROOT
SEEDS = [2026, 2027, 2028]


def main():
    prepare.main(include_historical_tables=False)
    manifest = prepare.read_json('paper/evidence.json')
    sources = {}
    rows = []
    for name, expected in [('grouping_repair_curve', 18), ('component_selection_study', 18),
                           ('compact_scratch_study', 6)]:
        path = f'results/{name}/summary.json'
        study = prepare.read_json(path)
        assert study['status'] == 'completed' and len(study['results']) == expected
        assert not study['official_test_evaluated']
        sources[name] = study
        manifest['sources_sha256'][path] = prepare.digest(ROOT/path)
        audit = f'results/{name}/completion_audit.json'
        assert prepare.read_json(audit)['status'] == 'passed'
        manifest['sources_sha256'][audit] = prepare.digest(ROOT/audit)
        for r in study['results']:
            model = f"results/{name}/{r['dataset']}/seed_{r['seed']}"
            if name != 'compact_scratch_study': model += '/models/'+r['case']
            saved = prepare.read_json(model+'/result.json')
            assert saved == r
            manifest['sources_sha256'][model+'/result.json'] = prepare.digest(ROOT/(model+'/result.json'))
            assert r['snapshot_epochs'][-1] == r['config']['epochs']
            assert r['real_trainable_parameters'] == (232266 if r['dataset']=='cifar10' else 44794)
            final = r['snapshots'][-1]
            assert final['epoch'] == r['config']['epochs']
            assert final['model_and_logits_reload_exact']
            assert final['optimizer_counts'] == r['optimizer_counts']
            rows.append({'study':name, 'dataset':r['dataset'], 'seed':r['seed'],
                'case':r.get('case', 'scratch'), 'final_epoch':final['epoch'],
                'validation':final['metrics']['validation'], 'updates':r['optimizer_counts']})
    lookups = {name:{(r['dataset'],r['seed'],r.get('case','scratch')):r for r in s['results']}
               for name,s in sources.items()}
    methods = [
        ('grouping_repair_curve','original','Fixed set: intact',False),
        ('grouping_repair_curve','role_100_0','Fixed set: roles kept',False),
        ('grouping_repair_curve','free_100_0','Fixed set: roles free',False),
        ('component_selection_study','unit_energy','Selection: unit energy',False),
        ('component_selection_study','unit_search','Selection: unit search',False),
        ('component_selection_study','component_search','Selection: components',False),
        ('compact_scratch_study','scratch','Scratch: final',False),
        ('compact_scratch_study','scratch','Scratch: CE-selected',True)]
    output_rows, means = [], {}
    for ds,title,parent_path in [('cifar10','CIFAR-10','results/grouping_mechanism_study/parent_validation_replays.json'),
                                 ('eurosat','EuroSAT','results/eurosat_grouping_fp32_replication/parent_replays.json')]:
        parent = prepare.read_json(parent_path)
        means[ds] = {'parent':{m:sum(r['validation'][m] for r in parent.values())/3
                              for m in ('accuracy','cross_entropy')}}
    parent_values = [v for ds in ('cifar10','eurosat') for v in
                     (100*means[ds]['parent']['accuracy'],means[ds]['parent']['cross_entropy'])]
    output_rows.append('Parent (uncompressed) & '+ ' & '.join(f'{x:.2f}' if i%2==0 else f'{x:.3f}'
                                                           for i,x in enumerate(parent_values)))
    for study,case,label,secondary in methods:
        values=[]
        for ds in ('cifar10','eurosat'):
            records=[lookups[study][ds,seed,case] for seed in SEEDS]
            measured=[r['secondary_selected']['metrics']['validation'] if secondary else
                      r['snapshots'][-1]['metrics']['validation'] for r in records]
            metric={m:sum(v[m] for v in measured)/3 for m in ('accuracy','cross_entropy')}
            means[ds][study+'/'+case+('/secondary' if secondary else '')]=metric
            values.extend([100*metric['accuracy'],metric['cross_entropy']])
        output_rows.append(label+' & '+' & '.join(f'{x:.2f}' if i%2==0 else f'{x:.3f}' for i,x in enumerate(values)))
    prepare.table('accuracy',
        'Validation accuracy (\\%) and CE, means over three seeds. Compact rows share architecture and real parameter count, but differ in retained sets and training budgets. Inherited: final epoch30; scratch: final epoch200/50 (CIFAR/EuroSAT), with a separately labeled CE-selected secondary row. Parent checkpoints are validation-selected. No test inference.',
        'tab:accuracy', 'lrrrr', 'Condition & CIFAR & CE & EuroSAT & CE', output_rows)
    # Check the reported trajectory gaps independently of the analysis summary.
    gaps=[]
    for ds in ('cifar10','eurosat'):
        for case in ('role_100_0','free_100_0'):
            seed_gaps=[]; seed_ce=[]
            for seed in SEEDS:
                def curve(c,m):
                    r=lookups['grouping_repair_curve'][ds,seed,c]
                    assert [h['epoch'] for h in r['history']]==list(range(1,31))
                    return [r['snapshots'][0]['metrics']['validation'][m]]+[h['validation'][m] for h in r['history']]
                a,b=curve('original','accuracy'),curve(case,'accuracy')
                c,d=curve('original','cross_entropy'),curve(case,'cross_entropy')
                seed_gaps.append([100*(x-y) for x,y in zip(a,b)])
                seed_ce.append([y-x for x,y in zip(c,d)])
            mean=lambda curves:[sum(t)/3 for t in zip(*curves)]
            g,ce=mean(seed_gaps),mean(seed_ce)
            gaps.append({'dataset':ds,'case':case,'initial_gap_pp':g[0], 'final_gap_pp':g[-1],
                'signed_time_mean_gap_pp':sum((g[t]+g[t+1])/2 for t in range(30))/30,
                'final_ce_mixed_minus_intact':ce[-1]})
    for path in ['docs/HAMILTON_GROUPING_MATH.md','results/hamilton_grouping_math/checks.json',
                 'results/repair_cost_analysis/summary.json','docs/PAPER_CONTRIBUTION_2026-11-28.md']:
        manifest['sources_sha256'][path]=prepare.digest(ROOT/path)
    assert prepare.read_json('results/hamilton_grouping_math/checks.json')['status']=='passed'
    manifest.update(completed_study_model_rows=rows, completed_study_row_count=len(rows),
        completed_study_means=means, matched_trajectory_gaps=gaps,
        manuscript_focus='explanatory grouping study, not a new pruning method or QNN-versus-real benchmark',
        printed_tables=['accuracy','local_reconstruction','statistics'],
        historical_table_sources_not_printed=['budgets','seeds','synthetic'])
    manifest['generated_sha256']={p.relative_to(HERE).as_posix():prepare.digest(p)
        for p in sorted((HERE/'tables').glob('*.tex'))}
    manifest['generated_sha256']['references.bib']=prepare.digest(HERE/'references.bib')
    manifest['preparation_source_hashes']={p:prepare.digest(HERE/p) for p in ['prepare.py','prepare_completed.py']}
    (HERE/'evidence.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('Integrated42completed-model rows, final/secondary endpoints and full trajectory gaps.')


if __name__=='__main__':main()
