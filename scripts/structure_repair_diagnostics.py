"""B1--B3: structure-matched native pairs and prespecified frozen-BN repair."""
import argparse
from copy import deepcopy
import csv
import gc
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
from torch import nn

from scripts.attribution_ablation import Worker as PreviousWorker,mean_rows,pin as pin_attribution
from scripts.compensation_diagnostics import (ROOT,OLD,read,write,now,table,checked_old,
    native_path,load_native,assert_state_equal,awake)
from scripts.go_no_go_e0 import cache_data,parent_model
from scripts.cifar_grouping_severity import local_sources
from scripts.run_activation_queue import lock
from src.attribution_ablation import input_bank,all_first_epoch_losses
from src.structure_repair_diagnostics import (structure_fit,repair_frozen_bn,bn_buffers,
    assert_bn_fixed,frozen_bn_training)
from src.compensation_diagnostics import validation_modes
from src.cnn_training import seed_everything,first_update_audit,prepare_batch
from src.go_no_go_compensation import parent_bank,bn_masks
from src.go_no_go_data import test_guard
from src.go_no_go_resilient_io import sharing_retry
from src.go_no_go_training import repair
from src.data.cifar_cached import file_sha256

CONFIG='configs/structure_repair_diagnostics.json'
ATTR=ROOT/'results/attribution_ablation'


def attribution_folder(ds,seed,fraction,method,budget=0):
    if method=='A6':return ATTR/'runs'/'A6'/ds/str(seed)/str(fraction)/str(budget)
    if method=='sequential_GRAIL+proj':
        return ATTR/'runs'/'factorial'/ds/str(seed)/str(fraction)/'activation_hamilton_sequential'
    raise ValueError(method)


def normalize(row,folder):
    return {'dataset':row['dataset'],'seed':row['seed'],'fraction':row['fraction'],
        'accuracy':row.get('accuracy',row.get('validation_accuracy')),
        'ce':row.get('ce',row.get('validation_ce')),
        'CHECK_mse':row.get('CHECK_mse',row.get('CHECK_reconstruction_error')),
        'CHECK_per_site':row.get('CHECK_per_site',[]),
        'real_parameters':row['real_parameters'],'history':row.get('history',[]),
        'checkpoint_sha256':row['checkpoint_sha256'],'logits_sha256':row['logits_sha256'],
        'model_artifact':folder.relative_to(ROOT).as_posix(),'test_access':False}


def checked_attribution(folder):
    row=read(folder/'result.json')
    for filename,key in [('model.pt','checkpoint_sha256'),('validation_logits.pt','logits_sha256')]:
        if file_sha256(folder/filename)!=row[key]:raise ValueError('Attribution source artifact drift')
    return row


def normal_reference(ds,seed,fraction,method,budget):
    if method in ('C_direct','C_none','GRAIL+proj'):
        row,folder=checked_old(ds,seed,fraction,method,budget)
    elif method=='A6' and budget==30:
        folder=attribution_folder(ds,seed,fraction,method,budget);row=checked_attribution(folder)
    else:return None
    return normalize(row,folder)


def native_model(ds,seed,fraction,method,device):
    if method in ('C_direct','C_none','GRAIL+proj'):
        return load_native(native_path(OLD,ds,seed,fraction,method),device)[0]
    folder=attribution_folder(ds,seed,fraction,method)
    row=checked_attribution(folder)
    model,_=load_native(native_path(OLD,ds,seed,fraction,'C_none'),device)
    model.load_state_dict(torch.load(folder/'model.pt',map_location=device,weights_only=True)['model'])
    return model.eval()


def pin(config,freeze=False):
    previous=pin_attribution(read(ROOT/'configs/attribution_ablation.json'))
    names=local_sources([CONFIG,'scripts/structure_repair_diagnostics.py',
        'src/structure_repair_diagnostics.py','tests_torch/test_structure_repair_diagnostics.py'])
    sources={**previous['source_hashes'],**{name:file_sha256(ROOT/name) for name in names}}
    doc='results/structure_repair_diagnostics/PROTOCOL.md';sources[doc]=file_sha256(ROOT/doc)
    inputs=dict(previous['input_hashes'])
    paths={ATTR/'completion_audit.json',ATTR/'A5_BN_augmentation.csv',ATTR/'A5_loss_spikes.csv'}
    for ds in config['datasets']:
        for seed in config['seeds']:
            for fraction in config['B1_fractions']:
                folder=attribution_folder(ds,seed,fraction,'sequential_GRAIL+proj')
                for name in ('result.json','model.pt','validation_logits.pt'):paths.add(folder/name)
            for fraction in config['fractions']:
                folder=attribution_folder(ds,seed,fraction,'A6')
                for name in ('result.json','model.pt','validation_logits.pt'):paths.add(folder/name)
                for method in config['methods']:
                    for budget in config['budgets']:
                        ref=normal_reference(ds,seed,fraction,method,budget)
                        if ref:
                            folder=ROOT/ref['model_artifact']
                            for name in ('result.json','model.pt','validation_logits.pt'):paths.add(folder/name)
    inputs.update({p.relative_to(ROOT).as_posix():file_sha256(p) for p in paths})
    definition={'config':config,'source_hashes':sources,'input_hashes':inputs,
        'environment':previous['environment'],'prior_protocol_sha256':file_sha256(ATTR/'protocol.json'),
        'test_access':False,'validation_selection':False}
    path=ROOT/config['output']/'protocol.json'
    if path.exists() and read(path)!=definition:raise ValueError('B1--B3 frozen definition drift')
    if freeze and not path.exists():write(path,definition)
    return definition


class Worker(PreviousWorker):
    def structure(self,ds,seed,fraction,parent,bank,inputs,tensors,labels,mean,std):
        masks=bn_masks(parent,fraction)
        for variant in ['output_fit_then_project','activation_fit_in_family']:
            path=self.out/'runs'/'B1'/ds/str(seed)/str(fraction)/variant
            if (path/'result.json').exists():continue
            self.state(stage='B1_structure',dataset=ds,seed=seed,fraction=fraction,variant=variant)
            model,audit=structure_fit(parent,masks,bank,inputs,tensors,mean,std,variant,
                self.config['alpha'],self.config['fit_batch_size'])
            self.score(model,bank,parent,masks,tensors,labels,mean,std,path,
                {'dataset':ds,'seed':seed,'fraction':fraction,'variant':variant,'budget':0,'fits':audit})
            print(f'B1 {ds} seed{seed} f{fraction} {variant}: complete',flush=True)
            self.export()

    def modes(self,ds,seed,fraction,tensors,labels,mean,std):
        path=self.out/'runs'/'B2_modes'/ds/str(seed)/str(fraction)/'result.json'
        if path.exists():return
        self.state(stage='B2_modes',dataset=ds,seed=seed,fraction=fraction)
        model=native_model(ds,seed,fraction,'A6',self.config['device'])
        records=[]
        for bn,aug in [(False,False),(False,True),(True,False),(True,True)]:
            metrics=validation_modes(model,tensors['validation'],labels['validation'],mean,std,seed,
                self.config['validation_batch_size'],bn,aug)
            records.append({'dataset':ds,'seed':seed,'fraction':fraction,'method':'A6',
                'bn_train':bn,'training_augmentation':aug,**metrics})
        original=checked_attribution(attribution_folder(ds,seed,fraction,'A6'))
        if records[0]['accuracy']!=original['accuracy']:raise AssertionError('A6 native accuracy changed')
        write(path,{'rows':records,'native_accuracy_exact':True})

    def losses(self,ds,seed,fraction,horizon,tensors,labels,mean,std):
        path=self.out/'runs'/'B2_loss'/ds/str(seed)/str(fraction)/str(horizon)
        if (path/'result.json').exists():return
        self.state(stage='B2_first_epoch_loss',dataset=ds,seed=seed,fraction=fraction,horizon=horizon)
        model=native_model(ds,seed,fraction,'A6',self.config['device'])
        recipe={**read(ROOT/'configs/go_no_go_e0.json')['repair'],'epochs':horizon}
        batches=(len(tensors['train'])+recipe['batch_size']-1)//recipe['batch_size']
        last=path/'last.pt';stop=path/'FIRST_EPOCH_STOP'
        for p in (last,stop):
            if p.exists():p.unlink()
        def finish(row,counts):
            self.guard();stop.write_text('First epoch complete, original horizon retained.\n',encoding='utf-8')
        with all_first_epoch_losses(model,batches) as values:
            _,history,counts,_=repair(model,tensors,labels,mean,std,recipe,seed,last,stop,finish,
                lambda n:self.guard() if n%100==0 else None)
        if len(values)!=batches or values[0]<=0 or not all(np.isfinite(v) for v in values):
            raise AssertionError('B2 loss spike undefined/nonfinite')
        if horizon==30:
            original=checked_attribution(attribution_folder(ds,seed,fraction,'A6',30))
            check_history(history[0],original['history'][0])
        write(path/'result.json',{'dataset':ds,'seed':seed,'fraction':fraction,'method':'A6','horizon':horizon,
            'initial_loss':values[0],'max_loss':max(values),'spike_ratio':max(values)/values[0],
            'max_iteration':int(np.argmax(values))+1,'iterations':batches,'losses':values,'history':history,
            'optimizer_counts':counts,'original_30epoch_first_epoch_exact':horizon==30})
        print(f'B2 {ds} seed{seed} f{fraction} horizon{horizon}: spike {max(values)/values[0]:.3f}',flush=True)

    def training(self,ds,seed,fraction,method,budget,frozen,parent,bank,tensors,labels,mean,std):
        recipe_name='frozen_BN' if frozen else 'normal_BN'
        path=self.out/'runs'/'B3'/ds/str(seed)/str(fraction)/method/str(budget)/recipe_name
        if (path/'result.json').exists():return
        ref=None if frozen else normal_reference(ds,seed,fraction,method,budget)
        if ref:
            write(path/'result.json',{**ref,'method':method,'budget':budget,'recipe':recipe_name,
                'reused_original':True})
            return
        self.state(stage='B3_repair',dataset=ds,seed=seed,fraction=fraction,method=method,budget=budget,recipe=recipe_name)
        model=native_model(ds,seed,fraction,method,self.config['device'])
        expected=bn_buffers(model)
        affine={module_name+'.'+suffix:parameter.detach().clone() for module_name,layer in model.named_modules()
            if isinstance(layer,nn.modules.batchnorm._BatchNorm)
            for suffix,parameter in [('weight',layer.weight),('bias',layer.bias)]}
        recipe={**read(ROOT/'configs/go_no_go_e0.json')['repair'],'epochs':budget}
        if frozen:recipe['frozen_bn_running_stats']=True
        def progress(row,counts):
            self.state(stage='B3_repair',dataset=ds,seed=seed,fraction=fraction,method=method,
                budget=budget,recipe=recipe_name,epoch=row['epoch'])
            print(f'B3 {ds} seed{seed} f{fraction} {method} {recipe_name}: {row["epoch"]}/{budget}',flush=True)
        loop=repair_frozen_bn if frozen else repair
        model,history,counts,done=loop(model,tensors,labels,mean,std,recipe,seed,path/'last.pt',
            self.out/'STOP',progress)
        if not done:raise InterruptedError('B3 paused; completed epoch retained')
        if frozen:assert_bn_fixed(model,expected)
        if method=='A6' and not frozen:
            replay=read(self.out/'runs'/'B2_loss'/ds/str(seed)/str(fraction)/str(budget)/'result.json')
            check_history(history[0],replay['history'][0])
        changes={name:float(torch.linalg.vector_norm(value-model.state_dict()[name])) for name,value in affine.items()}
        self.score(model,bank,parent,bn_masks(parent,fraction),tensors,labels,mean,std,path,
            {'dataset':ds,'seed':seed,'fraction':fraction,'method':method,'budget':budget,'recipe':recipe_name,
             'history':history,'optimizer_counts':counts,'reused_original':False,
             'model_artifact':path.relative_to(ROOT).as_posix(),'BN_buffers_fixed_verified':frozen,
             'BN_affine_trainable':True,'BN_affine_l2_changes':changes})
        self.export()

    def export(self):
        scalar=lambda row:{k:v for k,v in row.items() if not isinstance(v,(dict,list))}
        metrics=['accuracy','ce','CHECK_mse','real_parameters']
        new=[read(p) for p in sorted((self.out/'runs'/'B1').glob('*/*/*/*/result.json'))]
        structures=[];paired=[];ranks=[]
        for row in new:
            ds,seed,fraction=row['dataset'],row['seed'],row['fraction']
            if row['variant']=='output_fit_then_project':
                old,folder=checked_old(ds,seed,fraction,'C_direct',0);reference=normalize(old,folder);name='C_direct'
            else:
                folder=attribution_folder(ds,seed,fraction,'sequential_GRAIL+proj')
                reference=normalize(checked_attribution(folder),folder);name='sequential_GRAIL+proj'
            structures.extend([row,{**reference,'variant':name,'budget':0}])
            paired.append({'dataset':ds,'seed':seed,'fraction':fraction,'variant':row['variant'],'reference':name,
                'accuracy_difference_pp':100*(row['accuracy']-reference['accuracy']),
                'ce_difference':row['ce']-reference['ce'],'CHECK_mse_difference':row['CHECK_mse']-reference['CHECK_mse']})
            ranks.extend([{'dataset':ds,'seed':seed,'fraction':fraction,**r} for r in row['fits'] if 'stacked_rank' in r])
        table(self.out/'B1_structure.csv',[scalar(r) for r in structures]+mean_rows(structures,['dataset','fraction','variant'],metrics))
        table(self.out/'B1_paired_differences.csv',paired+mean_rows(paired,['dataset','fraction','variant','reference'],
            ['accuracy_difference_pp','ce_difference','CHECK_mse_difference']))
        table(self.out/'B1_rank_checks.csv',ranks)
        table(self.out/'B1_CHECK_sites.csv',[{**{k:r[k] for k in ['dataset','seed','fraction','variant']},
            'site_index':i,**site} for r in structures for i,site in enumerate(r['CHECK_per_site'])])
        probes=[r for p in sorted((self.out/'runs'/'B2_modes').glob('*/*/*/result.json')) for r in read(p)['rows']]
        table(self.out/'B2_modes.csv',probes+mean_rows(probes,['dataset','fraction','method','bn_train','training_augmentation'],['accuracy','ce']))
        summaries=[]
        for row in probes:
            if row['bn_train'] or row['training_augmentation']:continue
            key=['dataset','seed','fraction'];part=[r for r in probes if all(r[k]==row[k] for k in key)]
            summary={**{k:row[k] for k in key},'method':'A6','accuracy':row['accuracy'],'ce':row['ce']}
            for bn,aug,name in [(True,False,'batch_bn'),(False,True,'augmentation'),(True,True,'combined')]:
                r=next(r for r in part if r['bn_train']==bn and r['training_augmentation']==aug)
                summary.update({name+'_accuracy':r['accuracy'],name+'_ce':r['ce'],name+'_accuracy_change_pp':100*(r['accuracy']-row['accuracy'])})
            summaries.append(summary)
        if summaries:
            with (ATTR/'A5_BN_augmentation.csv').open(encoding='utf-8',newline='') as handle:
                original=list(csv.DictReader(handle))
            keys=list(summaries[0]);numeric=[k for k in keys if k not in ['dataset','seed','fraction','method']]
            conditions={(r['dataset'],r['seed'],r['fraction']) for r in summaries}
            for r in original:
                if r['seed']=='mean' or r['method']!='C_direct':continue
                if (r['dataset'],int(r['seed']),float(r['fraction'])) not in conditions:continue
                summaries.append({**{k:float(r[k]) for k in numeric},'dataset':r['dataset'],'seed':int(r['seed']),
                    'fraction':float(r['fraction']),'method':'C_direct'})
            table(self.out/'B2_BN_augmentation.csv',summaries+mean_rows(summaries,['dataset','fraction','method'],numeric))
        loss=[read(p) for p in sorted((self.out/'runs'/'B2_loss').glob('*/*/*/*/result.json'))]
        loss_rows=[scalar(r) for r in loss]
        if loss:
            conditions={(r['dataset'],r['seed'],r['fraction'],r['horizon']) for r in loss}
            with (ATTR/'A5_loss_spikes.csv').open(encoding='utf-8',newline='') as handle:
                for r in csv.DictReader(handle):
                    if r['seed']=='mean' or r['method']!='C_direct':continue
                    key=(r['dataset'],int(r['seed']),float(r['fraction']),int(r['horizon']))
                    if key not in conditions:continue
                    loss_rows.append({'dataset':key[0],'seed':key[1],'fraction':key[2],'horizon':key[3],
                        'method':'C_direct',**{k:float(r[k]) for k in ['initial_loss','max_loss','spike_ratio']}})
        table(self.out/'B2_loss_spikes.csv',loss_rows+mean_rows(loss_rows,['dataset','fraction','method','horizon'],['initial_loss','max_loss','spike_ratio']))
        repair_rows=[read(p) for p in sorted((self.out/'runs'/'B3').glob('*/*/*/*/*/*/result.json'))]
        table(self.out/'B3_repair.csv',[scalar(r) for r in repair_rows]+mean_rows(repair_rows,
            ['dataset','fraction','method','budget','recipe'],metrics))
        differences=[]
        for r in repair_rows:
            if r['recipe']!='frozen_BN':continue
            keys=['dataset','seed','fraction','method','budget']
            normal=next((x for x in repair_rows if x['recipe']=='normal_BN' and all(x[k]==r[k] for k in keys)),None)
            if normal:
                differences.append({**{k:r[k] for k in keys},'accuracy_difference_pp':100*(r['accuracy']-normal['accuracy']),
                    'ce_difference':r['ce']-normal['ce'],'CHECK_mse_difference':r['CHECK_mse']-normal['CHECK_mse']})
        table(self.out/'B3_paired_differences.csv',differences+mean_rows(differences,['dataset','fraction','method','budget'],
            ['accuracy_difference_pp','ce_difference','CHECK_mse_difference']))
        progress={'B1_new_cells':len(new),'B1_expected':36,'B2_mode_cases':len(probes)//4,'B2_modes_expected':12,
            'B2_replays':len(loss),'B2_replays_expected':24,'B3_endpoints':len(repair_rows),'B3_expected':240,
            'B3_reused_controls':sum(r['reused_original'] for r in repair_rows),'test_access':False,
            'method_rule_selected':False,'updated_utc':now()}
        write(self.out/'progress.json',progress)
        self.report(progress)

    def report(self,progress):
        lines=['# Structure isolation and repair mechanism B1--B3','',
            '## Hypotheses and fixed definitions','',
            '[Protocol](PROTOCOL.md). Diagnostic, no GO gates, explored validation only, no test access or method selection.',
            'B1a projects each dense output fit immediately before fitting the next site; center/expanded-weight ridge matches C_direct.',
            'B1b constrains activation reconstruction maps at convolution sites, with the same zero center/expanded-map ridge as sequential GRAIL.',
            'The readout is real and its activation map remains unconstrained. Stacked-rank checks document final-kernel/map constraint equivalence.',
            'B3 uses one frozen-BN recipe: running buffers fixed, affine parameters trainable, dropout active, all other FT-low settings unchanged.','',
            '## Measurements','',json.dumps(progress,sort_keys=True),'',
            '[B1: native accuracy, CE, CHECK errors and parameter counts](B1_structure.csv).',
            '[B1: per-seed paired differences](B1_paired_differences.csv), [per-site CHECK](B1_CHECK_sites.csv), [rank checks](B1_rank_checks.csv).',
            '[B2: validation modes](B2_modes.csv), [A6 versus C_direct BN/augmentation changes](B2_BN_augmentation.csv), [full first-epoch spike ratios](B2_loss_spikes.csv).',
            '[B3: every frozen/normal endpoint](B3_repair.csv), [paired frozen-minus-normal differences](B3_paired_differences.csv).','',
            'Means require all three parent seeds. Accuracies in CSV are fractions; differences are percentage points.',
            'Separate3/30epoch cosine schedules; original exact normal controls are reused, not counted as independent runs.','',
            '## Interpretation and limitations','',
            'All outcomes, including negative accuracy/CE changes, are retained. Rank-deficient map constraints must be disclosed explicitly.',
            'BN/readout interventions can interact; this protocol does not establish a universal mechanism or deployment rule.',
            'Any future method rule must use FIT/CHECK and be proposed to the user before use.',
            'Earlier studies used official tests; this extension adds no test inference.','']
        (self.out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

    def finalize(self):
        self.export();progress=read(self.out/'progress.json')
        for key,value in [('B1_new_cells',36),('B2_mode_cases',12),('B2_replays',24),('B3_endpoints',240),('B3_reused_controls',84)]:
            if progress[key]!=value:raise AssertionError('Incomplete B diagnostics: '+key)
        definition=pin(self.config);checks=0
        for p in [*sorted((self.out/'runs'/'B1').glob('*/*/*/*/result.json')),
                  *sorted((self.out/'runs'/'B3').glob('*/*/*/*/*/*/result.json'))]:
            r=read(p);folder=ROOT/r['model_artifact'] if 'model_artifact' in r else p.parent
            for filename,key in [('model.pt','checkpoint_sha256'),('validation_logits.pt','logits_sha256')]:
                if file_sha256(folder/filename)!=r[key]:raise AssertionError('B artifact hash changed')
                checks+=1
        paths=sorted((self.out/'runs').rglob('*.json'))
        manifest={p.relative_to(self.out).as_posix():file_sha256(p) for p in paths}
        temporary=self.out/'records.zip.tmp'
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
            for p in paths:bundle.write(p,p.relative_to(self.out).as_posix())
            bundle.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
        with zipfile.ZipFile(temporary) as bundle:
            if bundle.testzip() is not None:raise AssertionError('B archive CRC failed')
            import hashlib
            for name,value in manifest.items():
                if hashlib.sha256(bundle.read(name)).hexdigest()!=value:raise AssertionError('B archive byte mismatch')
        temporary.replace(self.out/'records.zip')
        write(self.out/'completion_audit.json',{'status':'passed',**progress,'artifact_checks':checks,
            'source_checks':len(definition['source_hashes']),'input_checks':len(definition['input_hashes']),
            'table_hashes':{p.name:file_sha256(p) for p in sorted(self.out.glob('*.csv'))},
            'metadata_records':len(paths),'metadata_archive_sha256':file_sha256(self.out/'records.zip'),'completed_utc':now()})


def check_history(actual,expected):
    for key in ['train_augmented_loss','train_augmented_accuracy','learning_rate_end','validation']:
        if actual[key]!=expected[key]:raise AssertionError('A6 first-epoch replay differs from full normal-BN control')


def prepare(config):
    with lock('compression_curve_runner.lock'),test_guard():
        checks=[]
        for ds in config['datasets']:
            seed_everything(2026);model=parent_model(ds,2026,config['device'])
            tensors,labels,mean,std=cache_data(ds,config['device'])
            expected=bn_buffers(model)
            with frozen_bn_training(model):
                audit=first_update_audit(model,prepare_batch(tensors['train'][:16],mean,std),labels['train'][:16],
                    torch.optim.SGD(model.parameters(),lr=.001))
            assert_bn_fixed(model,expected)
            checks.append({'dataset':ds,**audit,'BN_buffers_fixed':True})
            del tensors,labels,mean,std,model;gc.collect();torch.cuda.empty_cache()
        definition=pin(config,True)
        write(ROOT/config['output']/'readiness.json',{'status':'passed','checks':checks,
            'source_count':len(definition['source_hashes']),'created_utc':now()})


def run(config):
    out=ROOT/config['output']
    with lock('compression_curve_runner.lock'),test_guard(),awake(),sharing_retry(out):
        pin(config)
        if not (out/'protocol.json').exists() or read(out/'readiness.json')['status']!='passed':raise RuntimeError('Prepare first')
        worker=Worker(config)
        try:
            for phase in ['native_checks','repair']:
                for ds in config['datasets']:
                    tensors,labels,mean,std=cache_data(ds,config['device'])
                    for seed in config['seeds']:
                        worker.state(stage='load_parent',phase=phase,dataset=ds,seed=seed)
                        seed_everything(seed);parent=parent_model(ds,seed,config['device'])
                        splits=('fit','check_calibration') if phase=='native_checks' else ('check_calibration',)
                        bank=parent_bank(parent,tensors,mean,std,config['fit_batch_size'],splits=splits)
                        if phase=='native_checks':
                            inputs=input_bank(parent,tensors['fit'],mean,std,config['fit_batch_size'])
                            for fraction in config['B1_fractions']:
                                worker.structure(ds,seed,fraction,parent,bank,inputs,tensors,labels,mean,std)
                            del inputs
                            for fraction in config['fractions']:
                                worker.modes(ds,seed,fraction,tensors,labels,mean,std)
                                for horizon in config['budgets']:
                                    worker.losses(ds,seed,fraction,horizon,tensors,labels,mean,std)
                        else:
                            for fraction in config['fractions']:
                                for method in config['methods']:
                                    for budget in config['budgets']:
                                        for frozen in (False,True):
                                            worker.training(ds,seed,fraction,method,budget,frozen,parent,bank,tensors,labels,mean,std)
                        worker.export();del parent,bank
                        gc.collect();torch.cuda.empty_cache()
                    del tensors,labels,mean,std;gc.collect();torch.cuda.empty_cache()
            worker.state(stage='final_audit');worker.finalize();worker.state(stage='completed')
            write(out/'state.json',{'status':'completed','updated_utc':now(),'test_access':False})
            print('B1--B3 complete; audit passed.',flush=True)
        except BaseException as exc:
            worker.export()
            write(out/'state.json',{'status':'interrupted' if isinstance(exc,InterruptedError) else 'failed',
                'exception':repr(exc),'updated_utc':now(),'test_access':False})
            raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true')
    args=parser.parse_args();config=read(ROOT/CONFIG);torch.set_num_threads(config['cpu_threads'])
    if args.prepare:prepare(config)
    elif args.run:run(config)
    else:parser.error('Choose --prepare or --run')


if __name__=='__main__':main()
