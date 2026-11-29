"""Inventory prior study documents and cross-check selected portfolio evidence.

This is a read-only scientific review, not a new experiment or inference replay.
It writes only its own CSV/JSON review artifacts. Model checkpoints, logits and
frozen numerical sources/configurations are not loaded or changed.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/research_portfolio_review_2026_11_29'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def branch(name):
    if name in {'rgb_pilot','cifar_cnn','cnn_multiseed','block_analysis','group_scalar',
                'cnn_compression','bn_compression','quaternion_merging'}:
        return 'representation_and_pairwise_redundancy'
    if name in {'internal_merging','internal_replication','multisource_compensation',
                'finetune_compression','eurosat_compression','direct_consumer_pilot',
                'direct_consumer_replication','resnet20_compression','resnet20_key_replication',
                'centered_maps_pilot','trainable_maps_pilot','tail_compensation_pilot','structure_cost_study'}:
        return 'structure_preserving_compensation'
    if name.startswith('compression_curve') or name.startswith('paper_a') or name in {
            'qnn_compression_review','structure_control','activation_sensitivity','no_bn_pilot'}:
        return 'compression_regimes_and_controls'
    if name.startswith('phm_') or name in {'resnet_structure_catalogue','structure_catalogue_audit',
                                          'resnet20_qstem_phm4_baseline'}:
        return 'adaptive_parameterization'
    if name in {'pseudolabel_repair','ssl_compression_pilot'}:
        return 'low_label_recovery'
    if name.startswith(('grouping_', 'eurosat_grouping_')) or name in {'learned_grouping','learned_grouping_pilot',
            'learned_grouping_compression','hard_forward_grouping','routing_bn_diagnostic',
            'resnet_component_reassembly_pilot','component_reassembly_diagnostic',
            'component_selection_study','compact_scratch_study','repair_cost_analysis',
            'cifar_grouping_severity'}:
        return 'grouping_reassembly_and_recovery'
    if name == 'phase0' or name in {'resnet20_baselines','resnet20_replication_baselines'}:
        return 'technical_foundation_and_baselines'
    raise ValueError('Unclassified study family: '+name)


def main():
    sources = {}
    def read(name):
        p = ROOT/name
        sources[name] = sha(p)
        return json.loads(p.read_text(encoding='utf-8-sig'))
    inventory = []
    for p in sorted((ROOT/'results').rglob('*.md')):
        if OUT in p.parents:
            continue
        name = p.relative_to(ROOT).as_posix()
        family = p.relative_to(ROOT/'results').parts[0]
        text = p.read_text(encoding='utf-8-sig')
        lines = text.splitlines()
        sources[name] = sha(p)
        inventory.append({'document': name, 'family': family, 'branch': branch(family),
            'role': p.stem, 'lines': len(lines), 'table_rows': sum(x.startswith('|') for x in lines),
            'title': next((x.lstrip('# ').strip() for x in lines if x.startswith('#')), ''),
            'mentions_test': 'test' in text.lower(), 'sha256': sources[name]})

    direct = read('results/direct_consumer_replication/summary.json')
    direct_effects = []
    for ds in ('cifar','eurosat'):
        for fraction in (.25,.5):
            pair = {}
            for case in ('q_comp','direct_q'):
                r = next(r for r in direct['aggregates'] if (r['dataset'],r['normalization'],r['fraction'],r['stage'],r['case']) == (ds,'bn',fraction,'after',case))
                assert abs(statistics.mean(x['accuracy'] for x in r['seed_values'])-r['mean_accuracy']) < 1e-12
                pair[case] = r
            assert pair['q_comp']['real_parameters'] == pair['direct_q']['real_parameters']
            by_seed = {r['seed']:r for r in pair['q_comp']['seed_values']}
            gains = [{'seed': r['seed'], 'accuracy_gain_pp': 100*(r['accuracy']-by_seed[r['seed']]['accuracy']),
                      'ce_difference': r['cross_entropy']-by_seed[r['seed']]['cross_entropy'],
                      'discovery_reused': ds=='cifar' and fraction==.5 and r['seed']==2026}
                     for r in pair['direct_q']['seed_values']]
            direct_effects.append({'dataset':ds,'fraction_removed_per_site':fraction,
                'real_parameters':pair['direct_q']['real_parameters'], 'seed_effects':gains,
                'mean_accuracy_gain_pp':statistics.mean(r['accuracy_gain_pp'] for r in gains),
                'comparator':'direct-Q versus map-fold; same victims/size, matched3epoch repair',
                'not_a_new_least_squares_method':True})

    internal = read('results/internal_replication/summary.json')
    multi = read('results/multisource_compensation/summary.json')
    replacement_effects = []
    for arch in ('cnn6','cnn8'):
        for removed in (4,8):
            old = [r for r in internal['rows'] if r['architecture']==arch and r['removed']==removed]
            new = [r for r in multi['rows'] if r['architecture']==arch and r['removed']==removed]
            gains = []
            projection_gains = []
            for seed in (2026,2027,2028):
                one = lambda rows,policy: next(r for r in rows if r['seed']==seed and r['policy']==policy)
                a,b,c = one(new,'multi_q'),one(old,'quaternion_exact'),one(old,'full_projected')
                assert a['real_parameters']==b['real_parameters']==c['real_parameters']
                gains.append(100*(a['evaluation']['validation']['accuracy']-b['evaluation']['validation']['accuracy']))
                projection_gains.append(100*(b['evaluation']['validation']['accuracy']-c['evaluation']['validation']['accuracy']))
            replacement_effects.append({'architecture':arch,'removed_units_at_one_site':removed,
                'multi_source_minus_pairwise_pp':gains,'mean_multi_source_minus_pairwise_pp':statistics.mean(gains),
                'constrained_fit_minus_unweighted_projection_pp':projection_gains,
                'mean_constrained_fit_minus_unweighted_projection_pp':statistics.mean(projection_gains),
                'reused_cells_not_independent_replications':True,
                'warning':'Data-weighted projection equals direct constrained fitting in the strong control.'})

    residual_effects = []
    resnet = [(2026,read('results/resnet20_compression/summary.json'))]
    for seed in (2027,2028):
        resnet.append((seed,read(f'results/resnet20_key_replication/seed_{seed}/summary.json')))
    for family in ('real','quaternion'):
        gains = []
        for seed,data in resnet:
            rows = {r['policy']:r for r in data['results'] if r['family']==family and r['fraction']==.5}
            assert rows['direct']['parameters']==rows['mapfold']['parameters']==rows['pruned']['parameters']
            gains.append({'seed':seed, 'direct_minus_mapfold_pp':100*(rows['direct']['after']['validation']['accuracy']-rows['mapfold']['after']['validation']['accuracy']),
                          'real_parameters':rows['direct']['parameters']})
        residual_effects.append({'family':family,'seed_effects':gains,
                                'mean_direct_minus_mapfold_pp':statistics.mean(r['direct_minus_mapfold_pp'] for r in gains)})

    phm = read('results/phm_initialization_pilot/summary.json')
    phm_local = []
    for block in (0,8):
        a,b = (next(r for r in phm['results'] if r['block']==block and r['initialization']==init)
               for init in ('q_control','from_q'))
        phm_local.append({'block':block,'q_check_mse':a['artifact_check_mse'],'phm_check_mse':b['artifact_check_mse'],
            'relative_check_mse_improvement':1-b['artifact_check_mse']/a['artifact_check_mse'],
            'extra_real_parameters':b['real_parameters']-a['real_parameters'],
            'classification_gain_not_measured_here':True})
    phm_compression = read('results/phm_basis_compression_pilot/summary.json')

    final = read('results/paper_a_final/summary.json')
    old_protocol = read('results/paper_a_final/protocol.json')
    new_protocol = read('results/eurosat_grouping_fp32_replication/protocol.json')
    path = '.cache/eurosat/prepared/split_indices.npz'
    same_euro = old_protocol['data_hashes'][path] == new_protocol['input_hashes'][path]
    assert final['test_evaluated'] and final['cifar_historically_seen'] and same_euro
    test_effects = [r for r in final['paired_effects'] if r['family']=='quaternion' and r['stage']=='after'
                    and r['fraction'] in (.25,.5,.75) and r['comparison']=='greedy_comp - bn_pruned']

    review_inputs = ['PROJECT.md','LITERATURE.md','references.bib','docs/STRUCTURE_HYPOTHESIS.md',
        'docs/archive/LITERATURE_2026-11-07.md','scripts/review_research_portfolio.py']
    for name in review_inputs:
        sources[name] = sha(ROOT/name)
    summary = {'status':'completed','review_date':'2026-11-29',
        'scope':'Cross-line source/report review and saved-JSON arithmetic checks; no weights/logits loaded, new training or forward passes.',
        'coverage':{'result_markdown_documents':len(inventory),
                    'report_documents':sum(r['role']=='REPORT' for r in inventory),
                    'study_families':len(set(r['family'] for r in inventory)),
                    'documents_by_branch':dict(Counter(r['branch'] for r in inventory))},
        'source_hashes':sources,'direct_consumer_effects':direct_effects,
        'single_site_compensation_effects':replacement_effects,'residual_backbone_effects':residual_effects,
        'phm_local_effects':phm_local,'phm_compression_decision':phm_compression['decision'],
        'test_history':{'previous_test_checkpoint_evaluations':len(final['rows']),
            'cifar_official_test_previously_used':True,'eurosat_current_split_previously_used':same_euro,
            'eurosat_split_sha256':old_protocol['data_hashes'][path],
            'new_grouping_studies_have_no_test_predictions':True,
            'scope_warning':'Unopened is false for the entire project. A later test evaluation can be reported with prior access disclosed, not called the first blind holdout.',
            'selected_older_paired_test_effects':test_effects},
        'limitations':['Documents and reused checkpoints are not independent studies or training replications.',
            'This does not independently replay all predictions, rerun training or certify every old experiment.',
            'Architecture, masks, datasets, budgets and repair schedules differ; no pooled accuracy ranking.',
            'Positive effects versus weak or different-budget controls do not establish novelty.',
            'Literature checks are targeted, not an exhaustive priority search.'],
        'recommendation':'Reassess whole-quaternion selection plus structure-preserving compensation as the lead; develop one precise method/hypothesis beyond standard LS. Keep fair adaptive Q/PHM selection as an alternative and label-limited repair as a secondary direction. Current regrouping is supporting evidence, not mandatory narrative.'}
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'inventory.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(inventory[0]));writer.writeheader();writer.writerows(inventory)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'coverage':summary['coverage'],'direct_consumer':direct_effects,
                      'resnet_effects':residual_effects,'test_history':{k:v for k,v in summary['test_history'].items() if k!='selected_older_paired_test_effects'}},indent=2))


if __name__=='__main__':
    main()
