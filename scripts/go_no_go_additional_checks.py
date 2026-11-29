"""Registered FIT-only S5 and legacy-feature/GRAIL objective checks."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.go_no_go_e0 import ROOT,CONFIG,cache_data,parent_model,read,write,now,register
from scripts.cifar_grouping_severity import local_sources
from scripts.run_activation_queue import lock
from src.data.cifar_cached import file_sha256
from src.go_no_go_data import test_guard
from src.go_no_go_selection import taylor_fo,DegenerateTaylorImportance
from src.go_no_go_compensation import parent_bank,grail_map,verify_official
from src.compression import multilayer as old


def run():
    config=read(ROOT/CONFIG);out=ROOT/config['output'];torch.set_num_threads(config['cpu_threads'])
    paths=local_sources(['scripts/go_no_go_additional_checks.py','src/go_no_go_selection.py',
                         'tests_torch/test_go_no_go_selection.py'])
    definition={'sources':{p:file_sha256(ROOT/p) for p in paths},'S5':config['S5'],
                'seed_order':config['seeds'],'dataset_order':config['datasets'],
                'E0_protocol_sha256':file_sha256(out/'protocol.json'),
                'endpoints':'FIT-only numerical checks; no model-quality endpoint or true FIT labels.'}
    protocol=out/'additional_checks_protocol.json'
    if protocol.exists() and read(protocol)!=definition:raise ValueError('Additional check registration drift')
    write(protocol,definition)
    with lock('compression_curve_runner.lock'),test_guard():
        register(config)
        record={'started_utc':now(),'S5':[],'test_inference':False};start=time.perf_counter()
        try:
            for ds in config['datasets']:
                tensors,labels,mean,std=cache_data(ds,config['device'])
                for seed in config['seeds']:
                    parent=parent_model(ds,seed,config['device'])
                    result=taylor_fo(parent,tensors['fit'],mean,std,seed,config['S5'])
                    record['S5'].append({'dataset':ds,'seed':seed,**result})
                    write(out/'additional_checks.json',record)
                    print(f'S5 {ds} seed{seed}: all six sites nonconstant; zero fractions '+
                          str([r['numerically_zero_fraction'] for r in result['sites']]),flush=True)
                    del parent
                del tensors,labels,mean,std;torch.cuda.empty_cache()
            tensors,labels,mean,std=cache_data('cifar',config['device'])
            parent=parent_model('cifar',2026,config['device'],'real')
            masks=[]
            for site in old.sites(parent):
                conv,bn=old.producer(parent,site)
                masks.append(sorted(torch.argsort(bn.weight.detach().abs(),descending=True,stable=True)[:conv.out_channels//2].cpu().tolist()))
            bank=parent_bank(parent,tensors,mean,std,config['fit_batch_size'],splits=('fit',))
            record['official_grail']=verify_official(parent,masks,bank,config['ridge_alpha'])
            comparisons=[]
            for i,site in enumerate(old.sites(parent)):
                gram=bank['fit'][i]['gram'].numpy();kept=masks[i];width=len(gram)
                legacy=np.zeros((width,len(kept)));legacy[kept,np.arange(len(kept))]=1.
                moments=old.SiteMoments(gram,1,False)
                for victim in sorted(set(range(width))-set(kept)):
                    legacy[victim]=moments.fit(victim,kept,config['ridge_alpha'],'real')[0]
                official=grail_map(gram,kept,config['ridge_alpha']).numpy()
                source=old.consumer(parent,site)
                outgoing=masks[i+1] if i+1<len(masks) else list(range(source.out_features))
                w=source.weight.detach().cpu().double().numpy()[outgoing]
                merged=lambda b:np.einsum('oihw,ik->okhw',w,b) if w.ndim==4 else w@b
                a,b=merged(legacy),merged(official)
                comparisons.append({'site':list(site),'relative_map_difference':float(np.linalg.norm(legacy-official)/np.linalg.norm(official)),
                    'relative_merged_weight_difference':float(np.linalg.norm(a-b)/np.linalg.norm(b)),
                    'kept_identity':True,'same_positive_ridge':True})
            record['legacy_unconstrained_C_feat_vs_GRAIL']={'equivalent':False,
                'reason':'Legacy residual-only reconstruction fixes kept columns to identity; official GRAIL ridge reconstructs all columns.',
                'per_site':comparisons}
            record.update(status='passed',completed_utc=now(),wall_seconds=time.perf_counter()-start)
        except BaseException as exc:
            record.update(status='failed',exception=repr(exc),updated_utc=now())
            if isinstance(exc,DegenerateTaylorImportance):
                record['failed_S5']={'dataset':ds,'seed':seed,**exc.report}
                (out/'STOP').write_text('S5 numerical stop: review additional_checks.json before resuming.',encoding='utf-8')
            raise
        finally:write(out/'additional_checks.json',record)


if __name__=='__main__':run()
