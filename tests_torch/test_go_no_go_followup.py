from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.go_no_go_e1 import pair_records,pair_mask,restricted_statistics,greedy_direct_masks,wanda_scores
from src.go_no_go_compensation import parent_bank
from src.compression.internal_merging import fit_pairs,select_pairs
from src.compression.direct_consumer import q_normal_equations
from src.go_no_go_training import repair,epoch_lr
from src.finetuning import finetune
from tests_torch.test_go_no_go import fixture


def test_pairwise_moments_match_existing_raw_pair_selector_and_extend_to75percent():
    rng=np.random.default_rng(73);values=rng.normal(size=(5,10,4,4))
    kernel=rng.normal(size=(4,2,4,3,3));energy=np.square(kernel).sum((0,1,3,4))
    x=values.reshape(-1,4,4).transpose(0,2,1).reshape(-1,16)
    actual=pair_records(x.T@x,energy);expected=fit_pairs(values,kernel)
    # Existing raw implementation averages over positions and components.
    scale=len(x)
    for a,b in zip(actual,expected):
        assert (a['keeper'],a['victim'])==(b['keeper'],b['victim'])
        assert a['fit_selection_score']/scale==pytest.approx(b['fit_selection_score'],rel=1e-10)
    assert pair_mask(actual,4,2)==sorted(set(range(4))-{r['victim'] for r in select_pairs(expected,2)})
    assert len(pair_mask(actual,4,3))==1


def test_candidate_moment_restriction_matches_explicit_raw_patch_selection():
    rng=np.random.default_rng(104);x=rng.normal(size=(45,4*3*9));y=rng.normal(size=(45,8))
    stats={'g':x.T@x,'b':x.T@y,'yy':float(np.square(y).sum())}
    g,b,yy=restricted_statistics(stats,[0,2],3,9,2,True)
    chosen=np.array([c*27+u*9+k for c in range(4) for u in (0,2) for k in range(9)])
    xx=x[:,chosen];eg,eb=q_normal_equations(xx.T@xx,xx.T@y,2)
    np.testing.assert_allclose(g,eg,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(b,eb,rtol=1e-12,atol=1e-12)


def test_s6_brute_force_path_on_full_synthetic_cnn():
    parent,tensors,mean,std=fixture()
    tensors={k:v.repeat(42,1,1,1)[:500] for k,v in tensors.items()}
    bank=parent_bank(parent,tensors,mean,std,100,splits=('fit',))
    masks,audit=greedy_direct_masks(parent,bank,tensors['fit'],mean,std,.5,.001,100)
    assert len(masks)==6 and all(len(m)==1 for m in masks)
    assert audit['fresh_candidate_solves']==12 and audit['CHECK_used'] is False
    assert audit['fast_inverse_updates'] is False


def training_fixture():
    parent,tensors,mean,std=fixture()
    tensors={'train':tensors['fit'],'validation':tensors['check_calibration']}
    labels={k:torch.arange(12)%10 for k in tensors}
    config=json.loads(Path('configs/go_no_go_e0.json').read_text())['repair']
    config={**config,'epochs':2,'batch_size':4,'mixed_precision':False}
    return parent,tensors,labels,mean,std,config


def test_validation_adapter_matches_verified_finetune_and_resumes_exactly(tmp_path):
    parent,tensors,labels,mean,std,config=training_fixture()
    expected,_=finetune(deepcopy(parent),tensors,labels,mean,std,config,2026)
    direct,history,counts,done=repair(deepcopy(parent),tensors,labels,mean,std,config,2026,tmp_path/'full.pt')
    assert done and counts=={'attempted':6,'successful':6}
    assert all(torch.equal(v,direct.state_dict()[k]) for k,v in expected.state_dict().items())
    def interrupted(step):
        if step==4:raise InterruptedError('synthetic mid-epoch interruption')
    with pytest.raises(InterruptedError):
        repair(deepcopy(parent),tensors,labels,mean,std,config,2026,tmp_path/'resume.pt',after_batch=interrupted)
    resumed,*_=repair(deepcopy(parent),tensors,labels,mean,std,config,2026,tmp_path/'resume.pt')
    assert all(torch.equal(v,resumed.state_dict()[k]) for k,v in expected.state_dict().items())


def test_rewind_replays_final_parent_lr_values_and_resumes(tmp_path):
    parent,tensors,labels,mean,std,config=training_fixture()
    start=epoch_lr(.001,.00001,50,48)
    config={**config,'schedule':'epoch_cosine','learning_rate':start,
            'epoch_schedule':{'base':.001,'minimum':.00001,'total':50,'offset':48}}
    model,history,_,_=repair(deepcopy(parent),tensors,labels,mean,std,config,2026,tmp_path/'rewind.pt')
    assert history[0]['learning_rate_end']==pytest.approx(epoch_lr(.001,.00001,50,49))
    assert history[1]['learning_rate_end']==pytest.approx(.00001)
    resumed,*_=repair(deepcopy(parent),tensors,labels,mean,std,config,2026,tmp_path/'rewind.pt')
    assert all(torch.equal(v,resumed.state_dict()[k]) for k,v in model.state_dict().items())


def test_followup_full_native_train_save_reload_path(tmp_path):
    from scripts.go_no_go_followup import Worker,target_path
    from scripts.go_no_go_e0 import read,write
    from src.go_no_go_compensation import bn_masks
    parent,tensors,mean,std=fixture()
    tensors={**tensors,'train':tensors['fit'],'validation':tensors['check_calibration']}
    labels={k:torch.arange(12)%10 for k in ('train','validation')}
    config=read(Path('configs/go_no_go_e0.json'))
    config={**config,'output':str(tmp_path),'device':'cpu','fit_batch_size':4,
            'repair':{**config['repair'],'batch_size':4,'mixed_precision':False}}
    write(tmp_path/'compute_estimate.json',{'estimated_total_gpu_seconds':1000})
    write(tmp_path/'E0_compute_usage.json',{'elapsed_seconds':0})
    worker=Worker(config);masks=bn_masks(parent,.5)
    bank=parent_bank(parent,tensors,mean,std,4)
    source_config={'quaternion_widths':[2,2,2],'real_widths':[4,4,4],'dropout':[0,0,0],
                   'epochs':50,'learning_rate':.001,'minimum_learning_rate':.00001,'weight_decay':.0001}
    native=worker.native(parent,bank,tensors,mean,std,'cifar',2026,.5,'S2','C_direct',masks,source_config)
    target=target_path(tmp_path,'E1','cifar',2026,.5,'S2_C_direct',1)
    row=worker.run_model('E1',target,native,parent,bank,tensors,labels,mean,std,'cifar',2026,.5,
                         'S2','C_direct',1,source_config,masks)
    assert row['reload_exact'] and row['optimizer_counts']['successful']==3
    assert not row['test_inference']
    again=worker.run_model('E1',target,native,parent,bank,tensors,labels,mean,std,'cifar',2026,.5,
                           'S2','C_direct',1,source_config,masks)
    assert row==again
