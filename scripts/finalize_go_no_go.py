"""Close the E0--E3 record from verified metadata only; no model/data loading."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import zipfile

from scripts.archive_go_no_go import verify
from src.go_no_go_decision import evaluate,accuracy

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/go_no_go'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    sources={}
    def read(path):
        path=Path(path);sources[path.relative_to(ROOT).as_posix()]=sha(path)
        return json.loads(path.read_text(encoding='utf-8-sig'))
    rows=[read(p) for p in sorted((OUT/'E0').glob('*/seed_*/f_*/*/budget_*/result.json'))]
    for phase in ('E1','E2','E3'):
        archive=OUT/(phase+'_records.zip');csv=OUT/(phase+'_COMPLETED.csv');verify(archive,csv)
        sources[archive.relative_to(ROOT).as_posix()]=sha(archive);sources[csv.relative_to(ROOT).as_posix()]=sha(csv)
        with zipfile.ZipFile(archive) as z:
            rows += [json.loads(z.read(name)) for name in z.namelist() if name.startswith(phase+'/') and name.endswith('/result.json')]
    expected={'E0':378,'E1':360,'E2':378,'E3':72}
    counts=dict(Counter(r['phase'] for r in rows));assert counts==expected,counts
    config=read(ROOT/'configs/go_no_go_e0.json');gates=evaluate(rows,config['thresholds'])
    if (OUT/'summary.json').exists():
        assert gates==json.loads((OUT/'summary.json').read_text())['decisions']
    audits={phase:read(OUT/('completion_audit_'+phase+'.json')) for phase in expected}
    assert all(a['status']=='passed' for a in audits.values())
    def paired(ds,f,budget,right,recipe='FT-low'):
        chosen=[r for r in rows if r['dataset']==ds and r['fraction']==f and r['budget']==budget and
                r['selection']=='S1' and r['repair_recipe']==recipe and r['label_setting']=='CE']
        lookup={(r['seed'],r['method']):r for r in chosen}
        return [accuracy(lookup[s,'C_direct'])-accuracy(lookup[s,right]) for s in (2026,2027,2028)]
    def mean_accuracy(ds,f,budget,method,recipe='FT-low',phase='E2'):
        chosen={r['seed']:r for r in rows if r['phase']==phase and r['dataset']==ds and r['fraction']==f and
            r['budget']==budget and r['method']==method and r['repair_recipe']==recipe}
        assert len(chosen)==3
        return float(sum((accuracy(r) for r in chosen.values()),Fraction())/3)
    long=[];rewind=[];crossovers=[]
    for ds in ('cifar','eurosat'):
        for f in (.25,.5,.75):
            long.append({'dataset':ds,'fraction':f,'at30':{m:mean_accuracy(ds,f,30,m) for m in ('C_direct','GRAIL+proj','C_none','scratch')},
                         'scratch50':mean_accuracy(ds,f,50,'scratch')})
            for right in ('C_none','GRAIL+proj'):
                curve=[{'budget':b,'mean_gain_pp':float(sum(paired(ds,f,b,right),Fraction())/3)} for b in (0,1,3,10,30)]
                crossed=next((p['budget'] for p in curve if p['mean_gain_pp']<.5),None)
                crossovers.append({'dataset':ds,'fraction':f,'contrast':'C_direct - '+right,'curve':curve,
                    'smallest_tested_budget_below_half_pp':crossed,
                    'nonmonotone':any(b['mean_gain_pp']>a['mean_gain_pp'] for a,b in zip(curve,curve[1:]))})
        for budget in (10,30):
            for recipe in ('FT-low','LR-rewind'):
                rewind.append({'dataset':ds,'budget':budget,'recipe':recipe,
                    'accuracy':{m:mean_accuracy(ds,.75,budget,m,recipe,'E3') for m in ('C_direct','GRAIL+proj','C_none')},
                    'direct_minus_projection_pp':float(sum(paired(ds,.75,budget,'GRAIL+proj',recipe),Fraction())/3),
                    'direct_minus_none_pp':float(sum(paired(ds,.75,budget,'C_none',recipe),Fraction())/3)})
    ledgers=list(OUT.glob('*compute_usage.json'))
    if len(ledgers)!=2:raise FileNotFoundError('Original local runtime counters are needed to regenerate allocated hours; published measurements are in FINAL_SUMMARY.json.')
    reserved=sum(read(p)['elapsed_seconds'] for p in ledgers)/3600
    parent_records=list((OUT/'source_training_cost').glob('*/seed_*.json'))
    assert len(parent_records)==6,'Restore the six historical parent-cost records from the phase archives'
    parent_cost=sum(read(p)['epoch_wall_seconds'] for p in parent_records)/3600
    ready=read(OUT/'readiness.json');checks=read(OUT/'additional_checks.json')
    deviations=(OUT/'DEVIATIONS.md').read_text();sources['results/go_no_go/DEVIATIONS.md']=sha(OUT/'DEVIATIONS.md')
    sources['scripts/finalize_go_no_go.py']=sha(Path(__file__))
    final={'status':'E0_E1_E2_E3_complete','completed_utc':audits['E3']['updated_utc'],'endpoint_rows':counts,
        'rows_include_shared_artifacts':True,'decisions':gates,'E2_long_repair':long,'E3_rewind':rewind,
        'distinct_endpoint_artifact_paths':len({r.get('artifact_run_id',r['run_id']) for r in rows}),
        'new_nonzero_budget_trajectories':sum(r['budget']>0 and not r.get('reused_exact_condition',False) for r in rows),
        'crossovers':crossovers,'allocated_CUDA_session_hours':reserved,'historical_parent_epoch_hours':parent_cost,
        'official_GRAIL_relative_weight_error':ready['official_grail_actual_fit']['maximum_relative_weight_difference'],
        'legacy_unconstrained_feature_fit_equivalent_to_GRAIL':checks['legacy_unconstrained_C_feat_vs_GRAIL']['equivalent'],
        'pending_lower_priority':['label-axis','PHM relabeling Track B','optional real direct-fit E0b'],
        'test_inference':False,'new_forward_passes':0,'sources_sha256':sources,
        'figures_sha256':{p.name:sha(p) for p in sorted((OUT/'figures').glob('*.pdf'))}}
    (OUT/'FINAL_SUMMARY.json').write_text(json.dumps(final,indent=2)+'\n',encoding='utf-8')
    text=['# Completed go/no-go pilot: E0--E3','',
        'The registered serial queue completed on 29 November 2026 at 23:50 Europe/Warsaw.',
        'All four completion audits passed. Counts are endpoint rows, including exact-condition reuse; they are not independent parent seeds.','',
        '| Phase | Rows | Registered gate |','|---|---:|---|',
        *[f"| {p} | {n} | {gates[p]['verdict'] if p in gates else 'No gate'} |" for p,n in counts.items()],
        '',f"Mechanical verdict: **{gates['decision_summary']}**. Final scientific/publication choice belongs to the user.",'',
        '## Measured results','',
        'E0: direct-minus-GRAIL+projection native mean gains at 50% removal/site are +37.67 pp CIFAR and +69.17 pp EuroSAT; 6/6 parent pairs are positive.',
        'E1: S6 minus best baseline S4 gives +2.93 pp CIFAR and -1.03 pp EuroSAT; 4/6 pairs positive. E2/E3 therefore use S1.','',
        '### E2: complete 30-epoch means and full 50-epoch scratch','',
        '| Dataset | Removed/site | Direct30 | Projection30 | Removal30 | Scratch30 | Scratch50 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in long:text.append(f"| {r['dataset']} | {100*r['fraction']:.0f}% | "+' | '.join(f"{r['at30'][m]:.2f}" for m in ('C_direct','GRAIL+proj','C_none','scratch'))+f" | {r['scratch50']:.2f} |")
    text+=['','### E3: LR replay at 75% removal/site','',
        '| Dataset | Epochs | Recipe | Direct | Projection | Removal | Direct - projection | Direct - removal |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rewind:text.append(f"| {r['dataset']} | {r['budget']} | {r['recipe']} | "+' | '.join(f"{r['accuracy'][m]:.2f}" for m in ('C_direct','GRAIL+proj','C_none'))+f" | {r['direct_minus_projection_pp']:+.2f} | {r['direct_minus_none_pp']:+.2f} |")
    text+=['','### Smallest tested budget with signed mean advantage below 0.5 pp','',
        '| Dataset | Removed/site | Contrast | First tested budget | Nonmonotone |','|---|---:|---|---:|---|']
    for r in crossovers:text.append(f"| {r['dataset']} | {100*r['fraction']:.0f}% | {r['contrast']} | {r['smallest_tested_budget_below_half_pp']} | {r['nonmonotone']} |")
    text+=['','These are discrete, separately scheduled budgets, not continuous crossing-time estimates. Equality at 0.5 pp is not below the threshold.','',
        '## Interpretation','',
        'The direct-fit pipeline has a large zero-repair benefit in the tested settings. With the registered low-LR repair it is worse than GRAIL+projection after 30 epochs in all six dataset/removal means. LR rewinding improves 30-epoch accuracy at 75% removal but does not reverse the negative direct-minus-projection or direct-minus-removal mean signs at either tested budget or dataset.',
        'This supports an immediate-preservation result, not a generally better repaired initialization. It does not identify a causal mechanism, establish quaternion superiority or show that all possible repair recipes fail. No acceptance probability or method-priority claim is inferred.','',
        '## Checks and resources','',
        f"Official GRAIL class on actual real CNN6 FIT: maximum relative merged-weight error {final['official_GRAIL_relative_weight_error']:.3g} (<1e-6). Legacy residual-only real feature reconstruction is not identical to the positive-ridge all-channel GRAIL objective.",
        f'Allocated CUDA-session wall time: {reserved:.3f} hours, including CPU work while holding the device; this is not utilization-integrated GPU time. Historical six-parent epoch times: {parent_cost:.3f} hours, logged separately and excluding some setup/serialization. Native fits are shared across budgets; aliases have zero additional run cost.',
        f"The 1,188 endpoint rows refer to {final['distinct_endpoint_artifact_paths']} distinct checkpoint directories, including {final['new_nonzero_budget_trajectories']} newly executed nonzero-budget training trajectories. Parent-seed replication remains three per dataset.",
        'Local checkpoints/logits passed their phase audits. Completed CSV/ZIP pairs verify their exact metadata bytes. No new model forward pass or test access was performed during finalization. Earlier project test access remains disclosed.','',
        '## Files and remaining scope','',
        'Per-phase completed CSVs and metadata ZIPs retain all outcomes; restore with scripts/archive_go_no_go.py before reproducing frozen paths. FINAL_SUMMARY.json contains exact gates, curves and provenance. The four PDF figures in figures/ show E0/E1/E2/E3 comparisons.',
        'Lower-priority label-axis, optional real direct-fit E0b and PHM Track B remain unrun; they are outside the completed queue. The current compensation manuscript reports E0 only and needs revision before it can describe the full completed pilot.','',
        '## Deviations and preparation failures','',deviations]
    (OUT/'REPORT_go_no_go.md').write_text('\n'.join(text).rstrip()+'\n',encoding='utf-8')
    print('Finalized',counts,'verdict',gates['decision_summary'],'allocated hours',round(reserved,3))


if __name__=='__main__':main()
