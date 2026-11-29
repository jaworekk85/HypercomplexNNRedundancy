"""Exact, mechanical v2 GO criteria. Missing pairs are PENDING, not failures."""
from fractions import Fraction

DATASETS = ('cifar','eurosat')
SEEDS = (2026,2027,2028)


def accuracy(row):
    return Fraction(100*int(row['validation_correct']), int(row['validation_n']))


def contrast(rows, left, right, fraction, budget, selection='S1'):
    subset = [r for r in rows if r['method'] in (left,right) and r['fraction']==fraction
              and r['budget']==budget and r['selection']==selection
              and r['repair_recipe']=='FT-low' and r['label_setting']=='CE']
    lookup = {(r['dataset'],r['seed'],r['method']):r for r in subset}
    pairs=[]
    for ds in DATASETS:
        for seed in SEEDS:
            if (ds,seed,left) not in lookup or (ds,seed,right) not in lookup:
                return {'status':'PENDING','completed_pairs':len(pairs)}
            value=accuracy(lookup[ds,seed,left])-accuracy(lookup[ds,seed,right])
            pairs.append({'dataset':ds,'seed':seed,'gain_pp':float(value),'exact_gain':value})
    means={ds:sum((r['exact_gain'] for r in pairs if r['dataset']==ds),Fraction())/3 for ds in DATASETS}
    return {'status':'COMPLETE','paired_values':[{k:v for k,v in p.items() if k!='exact_gain'} for p in pairs],
            'mean_pp':{ds:float(v) for ds,v in means.items()},'positive_pairs':sum(r['exact_gain']>0 for r in pairs),
            '_means':means}


def clean(value):
    return {k:v for k,v in value.items() if not k.startswith('_')}


def evaluate(rows, thresholds):
    e0=contrast(rows,'C_direct','GRAIL+proj',.5,0)
    if e0['status']=='COMPLETE':
        passed=all(v>=Fraction(str(thresholds['E0']['mean_gain_pp_each_dataset'])) for v in e0['_means'].values()) and e0['positive_pairs']>=thresholds['E0']['positive_pairs_minimum']
        e0['verdict']='GO' if passed else 'NOT-GO'
    else:e0['verdict']='PENDING'
    e1={'verdict':'PENDING','note':'All required per-seed selection comparisons are not complete.'}
    baseline=('S1','S2','S3','S4','S5','S7')
    choices={};deltas=[]
    available={}
    for r in rows:
        if r['method']=='C_direct' and r['fraction']==.5 and r['budget']==0 and r['repair_recipe']=='FT-low' and r['label_setting']=='CE':
            available[r['dataset'],r['seed'],r['selection']]=r
    if all((ds,s,sel) in available for ds in DATASETS for s in SEEDS for sel in (*baseline,'S6')):
        for ds in DATASETS:
            mean=lambda sel:sum((accuracy(available[ds,s,sel]) for s in SEEDS),Fraction())/3
            best=min(baseline,key=lambda sel:(-mean(sel),sel))
            choices[ds]=best
            for seed in SEEDS:
                v=accuracy(available[ds,seed,'S6'])-accuracy(available[ds,seed,best])
                deltas.append((ds,seed,v))
        means={ds:sum((v for d,s,v in deltas if d==ds),Fraction())/3 for ds in DATASETS}
        passed=all(v>=Fraction(str(thresholds['E1']['mean_gain_pp_each_dataset'])) for v in means.values()) and sum(v>0 for d,s,v in deltas)>=thresholds['E1']['positive_pairs_minimum']
        e1={'verdict':'GO' if passed else 'NOT-GO','best_baseline_by_dataset':choices,
            'mean_pp':{d:float(v) for d,v in means.items()},'positive_pairs':sum(v>0 for d,s,v in deltas),
            'paired_values':[{'dataset':d,'seed':s,'gain_pp':float(v)} for d,s,v in deltas]}
    selection='S6' if e1['verdict']=='GO' else 'S1'
    e2={'verdict':'PENDING','selection':selection,'fractions':[]}
    if e1['verdict']!='PENDING':
        complete,passed=True,True
        for fraction in (.25,.5):
            none=contrast(rows,'C_direct','C_none',fraction,3,selection)
            proj=contrast(rows,'C_direct','GRAIL+proj',fraction,3,selection)
            if none['status']!='COMPLETE' or proj['status']!='COMPLETE':complete=False
            else:
                passed &= (all(v>=Fraction(str(thresholds['E2']['direct_minus_none_mean_pp_each_dataset'])) for v in none['_means'].values())
                           and none['positive_pairs']>=thresholds['E2']['positive_pairs_minimum_per_fraction']
                           and all(v>=Fraction(str(thresholds['E2']['direct_minus_projected_mean_pp_each_dataset'])) for v in proj['_means'].values()))
            e2['fractions'].append({'fraction':fraction,'direct_minus_none':clean(none),'direct_minus_projected':clean(proj)})
        if complete:e2['verdict']='GO' if passed else 'NOT-GO'
    verdict='PENDING'
    if e0['verdict']=='NOT-GO':verdict='STAY'
    elif e0['verdict']=='GO' and e2['verdict']=='GO':verdict='PIVOT'
    elif e0['verdict']=='GO' and e2['verdict']=='NOT-GO':verdict='PIVOT-WEAK'
    return {'E0':clean(e0),'E1':e1,'E2':e2,'decision_summary':verdict,
            'note':'Mechanical v2 verdict only; the final scientific/publication decision belongs to the user.'}
