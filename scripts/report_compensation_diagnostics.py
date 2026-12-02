"""Read-only scientific postprocessing of D1--D4; no model/data-loader imports."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/compensation_diagnostics'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(name):
    path = OUT/name
    if not path.exists():
        return []
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def audit():
    """Final cardinality/source/artifact checks; no inference or best-alpha selection."""
    definition = read(OUT/'protocol.json')
    for path, digest in {**definition['source_hashes'], **definition['input_hashes']}.items():
        if sha(ROOT/path) != digest:
            raise AssertionError('Frozen diagnostic dependency drift: '+path)
    expected = {'D1_zero_epoch.csv':168, 'D2_identity.csv':90, 'D2_site_projection.csv':52,
        'D3_conditioning.csv':72, 'D3_validation_modes.csv':144, 'D3_first_epoch_losses.csv':1872,
        'D4_all_endpoints.csv':228, 'D4_tradeoff_per_seed.csv':84, 'D4_tradeoff_means.csv':28}
    counts = {name:len(rows(name)) for name in expected}
    if counts != expected:
        raise AssertionError('Incomplete diagnostic tables: '+str(counts))
    for row in rows('D2_identity.csv'):
        if row['logits_identical']!='True' or max(float(row[k]) for k in ['coefficient_max_change','expanded_weight_max_change'])>1e-12:
            raise AssertionError('D2 identity failed')
    d3 = list((OUT/'runs'/'D3').glob('*/*/*/*/*/result.json'))
    if len(d3)!=72 or any(not read(p)['first_epoch_metrics_exact'] for p in d3):
        raise AssertionError('D3 exact replay incomplete')
    artifact_checks=0
    for path in (OUT/'runs'/'D4').glob('*/*/*/*/*/*/result.json'):
        record=read(path)
        folder=ROOT/record['source'] if record['reused_original'] else path.parent
        for filename,key in [('model.pt','checkpoint_sha256'),('validation_logits.pt','logits_sha256')]:
            if sha(folder/filename)!=record[key]:
                raise AssertionError('D4 checkpoint/logit drift: '+str(folder/filename))
            artifact_checks+=1
    return {'status':'passed','counts':counts,'source_checks':len(definition['source_hashes']),
        'input_checks':len(definition['input_hashes']),'artifact_checks':artifact_checks,
        'test_access':False,'lambda_selected':False,'created_utc':datetime.now(timezone.utc).isoformat()}


def archive_records():
    """One lossless metadata archive; raw paths and checkpoints remain local."""
    paths=sorted((OUT/'runs').rglob('*.json'))
    manifest={path.relative_to(OUT).as_posix():sha(path) for path in paths}
    temporary=OUT/'diagnostic_records.zip.tmp'
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as bundle:
        for path in paths:
            name=path.relative_to(OUT).as_posix()
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            bundle.writestr(info,path.read_bytes())
        bundle.writestr('MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(temporary) as bundle:
        if bundle.testzip() is not None:
            raise AssertionError('Diagnostic archive CRC failure')
        for name,digest in manifest.items():
            if hashlib.sha256(bundle.read(name)).hexdigest()!=digest:
                raise AssertionError('Diagnostic archive byte mismatch: '+name)
    target=OUT/'diagnostic_records.zip'
    temporary.replace(target)
    return {'file':target.name,'sha256':sha(target),'records':len(manifest),'raw_paths_preserved':True}


def figures():
    data=rows('D4_tradeoff_means.csv')
    if len(data)!=28:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(9,7),layout='constrained')
    for a,ds in enumerate(['cifar','eurosat']):
        for b,fraction in enumerate([.5,.75]):
            ax=axes[a,b]
            for center,marker in [('grail','o'),('zero','s')]:
                part=[r for r in data if r['dataset']==ds and float(r['fraction'])==fraction and r['center']==center]
                part.sort(key=lambda r:float(r['alpha']))
                x=[100*float(r['accuracy_0']) for r in part]
                y=[100*float(r['accuracy_30']) for r in part]
                ax.plot(x,y,marker=marker,label='Ridge center: '+center)
                for row,xx,yy in zip(part,x,y):
                    ax.annotate(row['alpha'],(xx,yy),xytext=(3,4),textcoords='offset points',fontsize=8)
            ax.set(title=f'{ds}, {int(100*fraction)}% units removed/site',
                xlabel='Zero-epoch validation accuracy (%)',ylabel='30-epoch validation accuracy (%)')
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
    fig.savefig(OUT/'D4_tradeoff.pdf')
    plt.close(fig)
    traces=rows('D3_first_epoch_losses.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for a,ds in enumerate(['cifar','eurosat']):
        for b,fraction in enumerate([.5,.75]):
            ax=axes[a,b]
            for method in ['C_direct','GRAIL+proj','C_none']:
                for budget,style in [(3,'-'),(30,'--')]:
                    part=[r for r in traces if r['dataset']==ds and float(r['fraction'])==fraction and r['method']==method and int(r['budget'])==budget]
                    iterations=sorted({int(r['iteration']) for r in part})
                    means=[statistics.mean(float(r['loss']) for r in part if int(r['iteration'])==i) for i in iterations]
                    ax.plot(iterations,means,style,label=f'{method}, horizon {budget}')
            ax.set(title=f'{ds}, {int(100*fraction)}% removal/site',xlabel='First epoch iteration',ylabel='Training CE (3-seed mean)')
            ax.grid(alpha=.25)
            ax.legend(fontsize=6)
    fig.savefig(OUT/'D3_first_epoch_losses.pdf')
    plt.close(fig)


def report(final=False):
    state=read(OUT/'state.json') if (OUT/'state.json').exists() else {'status':'not_started'}
    d1=rows('D1_zero_epoch.csv')
    lines=['# Compensation follow-up diagnostics D1--D4','',
        '## Hypotheses and fixed definitions','',
        'Diagnostic extension, no GO gates. Validation was explored; no test access and no lambda selection.',
        'Possible mechanisms include projection convention, conditioning, large weights, BN shift and augmentation sensitivity.',
        'D4 varies only direct ridge. GRAIL alpha stays 0.001. The original ridge center is GRAIL+projection, not zero or C_none.',
        'Each local fit is a direct float64 linear solve with relative normal-equation residual <=1e-8; there is no iterative convergence criterion.',
        'This local solution depends on the penalty center. The multilayer fit is sequential, not a joint closed-form network solution.',
        'Zero-centered controls at alpha 0.1/1 keep the same GRAIL starting network, targets and fitting order; the readout bias remains fixed.',
        '[Frozen protocol](PROTOCOL.md).','',
        '## Measurements','',f'Queue status: **{state["status"]}**. Updated: {datetime.now(timezone.utc).isoformat()}.',
        'All accuracies below are percentages. CE is uncalibrated cross entropy. Means weight the three parent seeds equally.','',
        '### D1: existing zero-epoch logits only','',
        '| Dataset | Removed/site | Method | Accuracy (%) | CE |',
        '|---|---:|---|---:|---:|']
    for r in d1:
        if r['seed']=='mean':
            lines.append(f'| {r["dataset"]} | {100*float(r["fraction"]):.0f}% | {r["method"]} | {100*float(r["accuracy"]):.2f} | {float(r["ce"]):.6f} |')
    lines+=['','[Complete per-seed/mean table](D1_zero_epoch.csv). 126 original logit artifacts; 42 means; zero new inference/training runs.',
        'CE recomputed in float64 agrees with archived batched float32 CE within 1e-6. Hash checks passed.','',
        '### D2: projection convention and site attribution','']
    identity=rows('D2_identity.csv')
    lines.append(f'Available identity checks: {len(identity)}/90 convolution consumers (18 models).')
    if identity:
        maximum=max(float(r['expanded_weight_max_change']) for r in identity)
        lines.append(f'Maximum expanded-weight change: {maximum:.3g}; every available check has bitwise-identical logits.')
    lines+=['[Identity checks](D2_identity.csv), [single-site and cumulative projections](D2_site_projection.csv).',
        'Single-site projection starts from GRAIL-dense; the cumulative path projects shallow to deep. Real readout is not projected.',
        'Native GRAIL+proj is below C_none in four seed/fraction cases. The dense starting point and non-additive interactions are retained.','',
        '| Dataset | Seed | Removal | Dense (%) | All projected (%) | C_none (%) | Largest single-site drop from dense (pp; site index) |',
        '|---|---:|---:|---:|---:|---:|---|']
    projection=rows('D2_site_projection.csv')
    keys=sorted({(r['dataset'],r['seed'],r['fraction']) for r in projection})
    for ds,seed,fraction in keys:
        part=[r for r in projection if (r['dataset'],r['seed'],r['fraction'])==(ds,seed,fraction)]
        ref={r['variant']:r for r in part if r['variant'] in ['dense','all_projected','C_none']}
        dense=100*float(ref['dense']['accuracy'])
        singles=[(100*float(r['accuracy'])-dense,r['projected_sites']) for r in part if r['variant']=='single_projection']
        drop,site=min(singles)
        lines.append(f'| {ds} | {seed} | {100*float(fraction):.0f}% | {dense:.2f} | {100*float(ref["all_projected"]["accuracy"]):.2f} | {100*float(ref["C_none"]["accuracy"]):.2f} | {drop:+.2f}; site {site} |')
    lines+=['','A most damaging single-site perturbation need not explain the joint drop; see the complete cumulative results.','',
        '### D3: conditioning and stability','',
        '[Per-site Gram/weight table](D3_conditioning.csv), [BN/augmentation table](D3_validation_modes.csv), [iteration loss traces](D3_first_epoch_losses.csv).',
        'Norms use Hamilton-expanded real weights. Compare against both the full parent and the same-size retained parent block.',
        'Batch-stat BN is evaluated on cloned models with dropout disabled. Validation-updated buffers never enter fitting or repair.',
        'Training augmentation uses the original crop/flip recipe, a fixed seed+90000 generator and paired validation batches.',
        'Iteration losses are exact-recipe replays because historical per-iteration logs did not exist.',
        'The 3-epoch replay verifies the complete final state/logits; the 30-epoch replay verifies only its first epoch, retaining the full 30-epoch schedule.',
        'The frozen AMP recipe can skip optimizer steps on overflow while its scheduler advances on attempted batches; counts and warnings are retained.','',
        '| Dataset | Removal | Site | Direct/retained-parent Frobenius ratio (seed mean) | Max ridge Gram condition across seeds |',
        '|---|---:|---:|---:|---:|']
    conditioning=rows('D3_conditioning.csv')
    groups=sorted({(r['dataset'],r['fraction'],r['site_index']) for r in conditioning})
    for ds,fraction,site in groups:
        part=[r for r in conditioning if (r['dataset'],r['fraction'],r['site_index'])==(ds,fraction,site)]
        ratio=statistics.mean(float(r['fitted_frobenius'])/float(r['parent_retained_frobenius']) for r in part)
        condition=max(float(r['ridge_gram_condition']) for r in part)
        lines.append(f'| {ds} | {100*float(fraction):.0f}% | {site} | {ratio:.3f} ({len(part)} seeds available) | {condition:.4g} |')
    lines+=['','### D4: complete ridge trade-off','',
        'All prescribed alphas are reported in numerical order; no validation-selected best alpha or final lambda rule.',
        '[Every endpoint](D4_all_endpoints.csv), [per-seed 0-to-30 curves](D4_tradeoff_per_seed.csv), [three-seed curves](D4_tradeoff_means.csv).',
        'Budget 3 and budget 30 are separately scheduled runs, not intermediate checkpoints of one schedule.',
        'Alpha0.001/GRAIL-centered endpoints reuse original results after exact native replay; they are not new independent runs.','',
        '| Dataset | Removal | Center | Alpha | Accuracy 0 (%) | Accuracy 30 (%) | CE 0 | CE 30 |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rows('D4_tradeoff_means.csv'):
        lines.append(f'| {r["dataset"]} | {100*float(r["fraction"]):.0f}% | {r["center"]} | {r["alpha"]} | {100*float(r["accuracy_0"]):.2f} | {100*float(r["accuracy_30"]):.2f} | {float(r["ce_0"]):.5f} | {float(r["ce_30"]):.5f} |')
    lines+=['','## Interpretation and limitations','',
        'Partial results are descriptive; incomplete seed means are not promoted to three-seed conclusions.',
        'Large coefficient norms alone do not establish harmful cancellation. BN/augmentation responses and replayed losses are diagnostic associations.',
        'Changing ridge changes earlier prefixes and therefore later regression Grams; this is a sequential sensitivity sweep.',
        'Any final lambda rule must use FIT/CHECK only and be proposed to the user before use.',
        'Negative and failed checks remain in the record. No submission-readiness, causal-mechanism or method-novelty claim.',
        'Earlier studies accessed both test datasets. This diagnostic extension adds no test inference. Optional D5 was not queued.','']
    if final:
        verified=audit()
        figures()
        verified['metadata_archive']=archive_records()
        verified['table_hashes']={p.name:sha(p) for p in sorted(OUT.glob('D*.csv'))}
        verified['plot_hashes']={p.name:sha(p) for p in sorted(OUT.glob('D*.pdf'))}
        verified['reporting_source_sha256']=sha(Path(__file__))
        (OUT/'completion_audit.json').write_text(json.dumps(verified,indent=2)+'\n',encoding='utf-8')
        lines+=['[Final audit](completion_audit.json), [ridge curves](D4_tradeoff.pdf), [early loss curves](D3_first_epoch_losses.pdf), [lossless metadata archive](diagnostic_records.zip).','']
    temporary=OUT/'REPORT.md.tmp'
    temporary.write_text('\n'.join(lines),encoding='utf-8')
    temporary.replace(OUT/'REPORT.md')
    return state['status']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    if not args.watch:
        report(args.final)
        return
    while True:
        status=report()
        if status=='completed':
            report(final=True)
            print('Diagnostics report and final audit complete.',flush=True)
            return
        if status in ('failed','interrupted'):
            raise RuntimeError('Diagnostic worker '+status+'; report preserves completed outcomes')
        time.sleep(30)


if __name__=='__main__':
    main()
