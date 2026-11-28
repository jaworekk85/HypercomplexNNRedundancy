"""Supplementary archived-logit and CUDA interrupted-training checks."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import torch

from scripts.compact_scratch_study import ROOT, CONFIG, load_fresh
from scripts.grouping_repair_curve import data
from scripts.resnet_component_reassembly_pilot import read, write, now
from src.cnn_training import evaluate, seed_everything
from src.compact_scratch import trajectory
from src.data.cifar_cached import file_sha256
from tests_torch.test_grouping_repair_curve import tiny_fixture


def main():
    config=read(ROOT/CONFIG); torch.set_num_threads(config['cpu_threads'])
    record={'started_utc':now(), 'scientific_training':False, 'official_test_evaluated':False,
            'archived_logit_replays':[], 'cuda_resume_checks':[]}
    for ds in config['datasets']:
        tensors,labels,mean,std=data(config,ds,'cuda')
        for seed in config['seeds']:
            folder=ROOT/'results/component_selection_study'/ds/f'seed_{seed}'/'models/unit_energy'
            model=load_fresh(config,ds,seed,'cuda')
            model.load_state_dict(torch.load(folder/'native.pt',map_location='cuda',weights_only=True)['model'])
            archived=torch.load(folder/'epoch_000/logits.pt',map_location='cpu',weights_only=True)
            for split in ('validation','check_calibration'):
                metrics,logits=evaluate(model,tensors[split],labels[split],mean,std,128)
                torch.testing.assert_close(torch.from_numpy(logits),archived['logits'][split],rtol=0,atol=0)
                torch.testing.assert_close(labels[split].cpu(),archived['labels'][split],rtol=0,atol=0)
            record['archived_logit_replays'].append({'dataset':ds,'seed':seed,
                'validation_and_check_logits_bitwise_exact':True,
                'native_sha256':file_sha256(folder/'native.pt'),
                'logits_sha256':file_sha256(folder/'epoch_000/logits.pt')})
            del model,archived
        del tensors,labels,mean,std
        torch.cuda.empty_cache()
    cache=ROOT/'.cache'/('scratch_cuda_replays_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'))
    for optimizer in ('SGD','AdamW'):
        base,_,tensors,labels,mean,std,recipe=tiny_fixture()
        initial=base.to('cuda'); tensors={s:x.to('cuda') for s,x in tensors.items()}
        labels={s:y.to('cuda') for s,y in labels.items()}; mean=mean.to('cuda');std=std.to('cuda')
        recipe.update(optimizer=optimizer,mixed_precision=True,order_seed_offset=40,augment_seed_offset=50)
        if optimizer=='SGD': recipe.update(momentum=.9,warmup_epochs=1,warmup_start_lr=.0005,milestones=[2],gamma=.1)
        def reload_model(path):
            replica=deepcopy(initial)
            replica.load_state_dict(torch.load(path,map_location='cuda',weights_only=True)['model'])
            return replica.eval()
        full=trajectory(deepcopy(initial),reload_model,tensors,labels,mean,std,recipe,31,cache/optimizer/'full',[0,1,2])
        def interrupt(count):
            if count==3: raise RuntimeError('technical interruption')
        try:
            trajectory(deepcopy(initial),reload_model,tensors,labels,mean,std,recipe,31,
                       cache/optimizer/'resume',[0,1,2],after_batch=interrupt)
        except RuntimeError as exc:
            if str(exc)!='technical interruption':raise
        else: raise AssertionError('Interruption hook did not run')
        resumed=trajectory(deepcopy(initial),reload_model,tensors,labels,mean,std,recipe,31,cache/optimizer/'resume',[0,1,2])
        assert full['optimizer_counts']==resumed['optimizer_counts']
        for name in ('epoch_002','selected_validation_ce'):
            a=torch.load(cache/optimizer/'full'/name/'model.pt',map_location='cpu',weights_only=True)['model']
            b=torch.load(cache/optimizer/'resume'/name/'model.pt',map_location='cpu',weights_only=True)['model']
            assert all(torch.equal(v,b[n]) for n,v in a.items())
        for a,b in zip(full['history'],resumed['history']):
            assert {k:v for k,v in a.items() if k!='epoch_seconds_including_evaluation'}=={
                k:v for k,v in b.items() if k!='epoch_seconds_including_evaluation'}
        record['cuda_resume_checks'].append({'optimizer':optimizer,'amp_enabled':True,
            'final_and_selected_state_exact':True,'history_exact_excluding_walltime':True,
            'counts':resumed['optimizer_counts']})
    record.update(status='passed',completed_utc=now(),cache=cache.relative_to(ROOT).as_posix(),
        source_hashes={p:file_sha256(ROOT/p) for p in ['scripts/check_compact_scratch_replays.py',
            'src/compact_scratch.py','scripts/compact_scratch_study.py',CONFIG]})
    write(ROOT/config['output']/'supplementary_replays.json',record)
    print('PASSED: six archived full validation/CHECK replays and both CUDA AMP interrupted resumes',flush=True)


if __name__=='__main__':main()
